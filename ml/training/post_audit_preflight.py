"""Evidence-backed preflight document for post-audit C0/C1 (no hand-flipped pass flags)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ml.evaluation.retrain_eval_core import (
    missing_object_thresholds,
    object_thresholds_required,
    threshold_at_oil_pixel_recall,
)
from ml.training.post_audit_budget import (
    BUDGET_VERIFICATION_PATH,
    LEDGER_PATH,
    PREFLIGHT_SUBLIMIT_S,
    TOTAL_BUDGET_S,
    budget_allows_preflight_gpu,
    budget_allows_training,
    load_budget_verification,
    preflight_gpu_eligibility,
    reconcile_ledger,
)
from ml.training.post_audit_g11_materialize import build_g11_materialization
from ml.training.post_audit_campaign import (
    CONTROLLER,
    GATE_SPECS,
    PLAN_PATH,
    REVIEW_PATH,
    TRAIN,
    sha256_file,
)
from ml.training.post_audit_reference import (
    A2_CHECKPOINT_SHA,
    A2_EXPERIMENT_ID,
    A2_REPORT_THRESHOLD,
    R1_CHECKPOINT_SHA,
    R1_EXPERIMENT_ID,
    R1_REPORT_THRESHOLD,
    verify_reference_checkpoint,
)

A2_DICE, A2_IOU = 0.2054, 0.1145
R1_DICE, R1_IOU = 0.2170, 0.1217
SCORE_TOL = 0.002
APPROVED_R1_AUDIT = "R1_v3"
DISQUALIFIED_R1_GLOB = "R1_v3_DISQUALIFIED_*"


def local_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def data_root() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def audit_dir(name: str) -> Path:
    return data_root() / "_audit_2026-12-02" / name


def _gate_record(gate_id: str, legacy: str, **fields: Any) -> Dict[str, Any]:
    rec = dict(fields)
    rec["canonical_id"] = gate_id
    return {gate_id: rec, legacy: {**rec, "legacy_key": legacy}}


def check_g01(repo: Path) -> Tuple[str, dict]:
    try:
        from ml.data.real.scene import assert_no_leakage

        split_path = repo / "data/splits/real_s1_v1_split.json"
        split = json.loads(split_path.read_text(encoding="utf-8"))
        assert_no_leakage(split)
        train_n = len(split["splits"]["train"])
        val_n = len(split["splits"]["val"])
        ok = train_n == 1798 and val_n == 386
        st = "pass" if ok else "fail"
        return st, {
            "status": st,
            "train_scenes": train_n,
            "val_scenes": val_n,
            "split_path": str(split_path.relative_to(repo)).replace("\\", "/"),
            "artifact_sha256": sha256_file(split_path),
            "evidence": "ml.data.real.scene.assert_no_leakage",
        }
    except Exception as exc:
        return "fail", {"status": "fail", "error": str(exc)}


def check_g04(repo: Path, *, run_pytest: bool) -> Tuple[str, dict]:
    from ml.training.post_audit_source_state import source_hashes
    out_path = repo / "reports/post_audit_training/ml_tests_last_run.txt"
    binding = out_path.with_name("ml_tests_source_validation.json")
    if run_pytest:
        before = source_hashes(repo)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        py = repo / ".venv312/Scripts/python.exe"
        if not py.is_file():
            py = Path(sys.executable)
        proc = subprocess.run(
            [str(py), "-m", "pytest", "ml/tests", "-q", "--tb=no"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=600,
        )
        body = (proc.stdout or "") + "\n" + (proc.stderr or "")
        out_path.write_text(body, encoding="utf-8")
        exit_code = proc.returncode
        unchanged = before == source_hashes(repo)
        binding.write_text(json.dumps({"completed_utc": local_now_iso(), "exit_code": exit_code,
                                      "sources_unchanged_during_tests": unchanged,
                                      "test_log_sha256": sha256_file(out_path),
                                      "sources": before}, indent=2), encoding="utf-8")
    else:
        if not out_path.is_file():
            return "fail", {"status": "fail", "reason": "ml_tests_last_run.txt missing"}
        raw = out_path.read_bytes()
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            body = out_path.read_text(encoding="utf-16", errors="replace")
        else:
            body = out_path.read_text(encoding="utf-8", errors="replace")
        if not binding.is_file():
            return "fail", {"status": "fail", "reason": "test output has no source validation record"}
        bound = json.loads(binding.read_text(encoding="utf-8"))
        exit_code = bound.get("exit_code", 1)
        unchanged = (bound.get("sources_unchanged_during_tests") is True
                     and bound.get("sources") == source_hashes(repo)
                     and bound.get("test_log_sha256") == sha256_file(out_path))
    summary_lines = [ln.strip() for ln in body.splitlines() if re.search(r"\d+ passed", ln)]
    summary = summary_lines[-1] if summary_lines else ""
    passed_m = re.search(r"(\d+) passed", summary)
    failed_m = re.search(r"(\d+) failed", summary)
    passed = int(passed_m.group(1)) if passed_m else 0
    failed_n = int(failed_m.group(1)) if failed_m else 0
    st = "pass" if failed_n == 0 and passed > 0 and exit_code == 0 and unchanged else "fail"
    return st, {
        "status": st,
        "command": ".venv312/Scripts/python.exe -m pytest ml/tests -q",
        "exit_code": exit_code,
        "passed": passed,
        "source_validation": str(binding.relative_to(repo)).replace("\\", "/"),
        "sources_current": unchanged,
        "artifact": str(out_path.relative_to(repo)).replace("\\", "/"),
        "artifact_sha256": sha256_file(out_path) if out_path.is_file() else None,
    }


def _load_jsonl_records(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def check_a2_object_complete(jsonl: Path) -> Tuple[bool, dict]:
    if not jsonl.is_file():
        return False, {"reason": "per_scene.jsonl missing"}
    recs = _load_jsonl_records(jsonl)
    if len(recs) != 386:
        return False, {"n_scenes": len(recs), "required": 386}
    oil50 = threshold_at_oil_pixel_recall(recs, 0.50)
    req = object_thresholds_required(0.92, oil50)
    missing = sum(1 for r in recs if missing_object_thresholds(r, req))
    return missing == 0, {
        "n_scenes": len(recs),
        "missing_object_thresholds": missing,
        "oil_pixel_recall_50_threshold": oil50.get("threshold"),
        "required_object_thresholds": list(req),
    }


def _reference_gate(
    metrics: dict,
    *,
    dice_exp: float,
    iou_exp: float,
    thr: float,
    expected_ckpt_sha: str,
) -> tuple[bool, list]:
    reasons: List[str] = []
    g = metrics.get("M1", {}).get("global_at_report_thr", {})
    rep_thr = metrics.get("report_threshold")
    if rep_thr is None:
        reasons.append("report_threshold missing at top level")
    elif abs(float(rep_thr) - thr) > 1e-9:
        reasons.append("report_threshold mismatch")
    g = metrics.get("M1", {}).get("global_at_report_thr", {})
    ck = str(metrics.get("checkpoint_sha256") or "")
    if ck.lower() != expected_ckpt_sha.lower():
        reasons.append("checkpoint_sha256 mismatch")
    if int(metrics.get("n_val_scenes", 0)) != 386:
        reasons.append("n_val_scenes != 386")
    if abs(float(g.get("dice", 0)) - dice_exp) > SCORE_TOL:
        reasons.append("dice out of tolerance")
    if abs(float(g.get("iou", 0)) - iou_exp) > SCORE_TOL:
        reasons.append("iou out of tolerance")
    return (len(reasons) == 0, reasons)


def check_g05(repo: Path) -> Tuple[str, dict]:
    a2_eval = audit_dir("a2_v3") / "eval_v3.json"
    r1_eval = audit_dir(APPROVED_R1_AUDIT) / "eval_v3.json"
    detail: Dict[str, Any] = {}
    a2_ok = r1_ok = False
    a2_v = verify_reference_checkpoint(A2_EXPERIMENT_ID, A2_CHECKPOINT_SHA)
    detail["a2_checkpoint_verify"] = a2_v
    if a2_eval.is_file():
        a2 = json.loads(a2_eval.read_text(encoding="utf-8"))
        ok, rs = _reference_gate(
            a2, dice_exp=A2_DICE, iou_exp=A2_IOU, thr=A2_REPORT_THRESHOLD,
            expected_ckpt_sha=A2_CHECKPOINT_SHA,
        )
        a2_ok = ok and bool(a2.get("a2_gate", {}).get("passed"))
        detail["a2_v3"] = {
            "eval_path": str(a2_eval),
            "a2_gate": a2.get("a2_gate"),
            "reference_checks": rs,
            "experiment_id_expected": A2_EXPERIMENT_ID,
        }
    else:
        detail["a2_v3"] = "eval_v3.json missing"
    r1_v = verify_reference_checkpoint(R1_EXPERIMENT_ID, R1_CHECKPOINT_SHA)
    detail["r1_checkpoint_verify"] = r1_v
    disqualified = list(data_root().glob("_audit_2026-12-02/R1_v3_DISQUALIFIED_*"))
    if disqualified:
        detail["r1_disqualified_runs"] = [str(p.name) for p in disqualified]
    if r1_eval.is_file():
        r1 = json.loads(r1_eval.read_text(encoding="utf-8"))
        ok, rs = _reference_gate(
            r1, dice_exp=R1_DICE, iou_exp=R1_IOU, thr=R1_REPORT_THRESHOLD,
            expected_ckpt_sha=R1_CHECKPOINT_SHA,
        )
        r1_ok = ok and bool(r1.get("r1_gate", {}).get("passed"))
        detail["r1_v3"] = {
            "eval_path": str(r1_eval),
            "r1_gate": r1.get("r1_gate"),
            "reference_checks": rs,
            "experiment_id_expected": R1_EXPERIMENT_ID,
        }
    else:
        detail["r1_v3"] = "not_started"
    st = "pass" if a2_ok and r1_ok else ("partial" if a2_ok or r1_ok else "fail")
    return st, {"status": st, **detail}


def check_g07_g08(repo: Path) -> Tuple[Tuple[str, dict], Tuple[str, dict]]:
    g07_path = repo / "reports/post_audit_training/g07_rng_recovery_evidence.json"
    g08_path = repo / "reports/post_audit_training/g08_finite_grad_evidence.json"
    g07_st = "pass" if g07_path.is_file() else "not_started"
    g08_st = "pass" if g08_path.is_file() else "not_started"
    g07 = {
        "status": g07_st,
        "artifact": str(g07_path.relative_to(repo)).replace("\\", "/") if g07_path.is_file() else None,
    }
    g08 = {
        "status": g08_st,
        "artifact": str(g08_path.relative_to(repo)).replace("\\", "/") if g08_path.is_file() else None,
    }
    if g07_path.is_file():
        try:
            ev = json.loads(g07_path.read_text(encoding="utf-8"))
            g07["pytest_passed"] = ev.get("passed")
            g07["behavioral_complete"] = ev.get("behavioral_g07_complete")
            if not ev.get("behavioral_g07_complete"):
                g07_st = "fail"
                g07["status"] = "fail"
                g07["note"] = "requires interrupted-vs-uninterrupted TRAIN resume evidence"
        except json.JSONDecodeError:
            g07_st = "fail"
            g07["status"] = "fail"
    if g08_path.is_file():
        try:
            ev = json.loads(g08_path.read_text(encoding="utf-8"))
            g08.update({k: ev.get(k) for k in ("finite_loss", "finite_grad_norm", "behavioral_g08_complete")})
            cpu_oom = ev.get("strict_oom_handler_cpu")
            if cpu_oom is not None:
                g08["strict_oom_refusal_cpu"] = bool(cpu_oom)
            g08["strict_oom_cuda_hardware"] = (
                (ev.get("probe") or {}).get("strict_oom_cuda_hardware") or ev.get("strict_oom_cuda_hardware")
            )
            if not ev.get("behavioral_g08_complete"):
                g08_st = "fail"
                g08["status"] = "fail"
                g08["note"] = "requires bounded TRAIN learning + strict OOM evidence"
        except json.JSONDecodeError:
            g08_st = "fail"
            g08["status"] = "fail"
    return (g07_st, g07), (g08_st, g08)


def build_preflight(repo: Path, *, run_pytest: bool = False) -> dict:
    gates: Dict[str, dict] = {}
    g01_st, g01 = check_g01(repo)
    gates["G01_dataset_split"] = {**g01, "status": g01_st}
    gates["G01"] = gates["G01_dataset_split"].copy()

    g04_st, g04 = check_g04(repo, run_pytest=run_pytest)
    gates["G04_ml_tests_full"] = {**g04, "status": g04_st}
    gates["G02_evaluator_numerics"] = {
        "status": g04_st,
        "evidence": "ml/tests test_retrain_eval* + object completion tests",
    }

    a2_jsonl = audit_dir("a2_v3") / "per_scene.jsonl"
    a2_eval = audit_dir("a2_v3") / "eval_v3.json"
    obj_ok, obj_meta = check_a2_object_complete(a2_jsonl)
    g03_ok = (
        obj_ok
        and (audit_dir("a2_v3") / "eval_run_manifest.json").is_file()
        and a2_eval.is_file()
    )
    if a2_eval.is_file():
        try:
            ev = json.loads(a2_eval.read_text(encoding="utf-8"))
            g03_ok = g03_ok and str(ev.get("checkpoint_sha256", "")).lower() == A2_CHECKPOINT_SHA.lower()
        except json.JSONDecodeError:
            g03_ok = False
    gates["G03_eval_provenance_resume"] = {
        "status": "pass" if g03_ok else "partial",
        "a2_eval_v3": a2_eval.is_file(),
        "a2_object_metrics_complete": obj_ok,
        **obj_meta,
    }

    g05_st, g05 = check_g05(repo)
    gates["G05_reference_gates"] = {**g05, "status": g05_st}

    gates["G06_baseline_m1_m6"] = {
        "status": "pass" if g05_st == "pass" else "not_started",
        "note": "M1–M6 from same eval_v3 aggregate as G05",
    }

    (g07_st, g07), (g08_st, g08) = check_g07_g08(repo)
    gates["G07_checkpoint_rng_recovery"] = {**g07, "status": g07_st}
    gates["G08_finite_grad_diagnostic"] = {**g08, "status": g08_st}

    g09_path = repo / "reports/post_audit_training/g09_gpu_lock_thermal_evidence.json"
    g09_st = "not_started"
    g09: Dict[str, Any] = {
        "artifact": str(g09_path.relative_to(repo)).replace("\\", "/") if g09_path.is_file() else None,
    }
    if g09_path.is_file():
        try:
            g09_ev = json.loads(g09_path.read_text(encoding="utf-8"))
            g09.update(g09_ev)
            if g09_ev.get("behavioral_g09_complete"):
                g09_st = "pass"
            else:
                g09_st = "fail"
            g09["status"] = g09_st
        except json.JSONDecodeError:
            g09_st = "fail"
            g09["status"] = "fail"
    else:
        g09_st = "partial"
        g09["status"] = "partial"
        g09["note"] = "run scripts/post_audit_capture_g09.py"
    lock_path = repo / "experiments/real_s1/.retrain_v2_gpu.lock"
    g09["active_lock"] = lock_path.is_file()
    gates["G09_gpu_lock_thermal"] = g09

    from ml.training.post_audit_c0_attempts import REGISTRY, load_registry

    reg = load_registry(repo)
    sup = repo / "scripts/post_audit_c0_supervisor.py"
    sup_txt = sup.read_text(encoding="utf-8") if sup.is_file() else ""
    g13_ok = (
        sup.is_file()
        and "wait_temp_stable" in sup_txt
        and "THERMAL_EXIT_CODE" in sup_txt
        and "fresh_new_argv" in sup_txt
    )
    incident = any(
        str(a.get("outcome") or "").startswith("thermal") for a in (reg.get("attempts") or [])
    )
    qual_mod = repo / "ml/training/c0_thermal_qualification.py"
    g13_startup = (
        g13_ok
        and incident
        and qual_mod.is_file()
        and "qualify_after_stable_cool" in qual_mod.read_text(encoding="utf-8")
    )
    gates["G13_c0_startup_readiness"] = {
        "status": "pass" if g13_startup else "partial",
        "supervisor_script": str(sup.relative_to(repo)).replace("\\", "/"),
        "qualification_module": str(qual_mod.relative_to(repo)).replace("\\", "/"),
        "attempt_registry": str(REGISTRY).replace("\\", "/"),
        "thermal_incident_documented": incident,
        "note": "static/startup readiness; does not require post-launch optimizer steps",
    }
    milestone = repo / "reports/post_audit_training/c0_runtime_milestone.json"
    gates["G13_c0_runtime_acceptance"] = {
        "status": "pass" if milestone.is_file() else "pending",
        "artifact": "reports/post_audit_training/c0_runtime_milestone.json",
        "required": ["epoch0_checkpoint", "global_step_advancing_x2"],
        "note": "POST-LAUNCH only; never blocks preflight G01-G12 or supervised spawn",
    }
    ledger = reconcile_ledger(repo)
    pf_eligible, pf_meta = preflight_gpu_eligibility(repo)
    train_budget_ok, train_meta = budget_allows_training(repo)
    codex = load_budget_verification(repo)
    from ml.training.post_audit_budget import load_active_budget_waiver

    waiver = load_active_budget_waiver(repo)
    g10_st = "pass" if pf_eligible and train_budget_ok else (
        "fail" if ledger.get("preflight_budget_exhausted") and not pf_eligible else "partial"
    )
    if waiver and train_budget_ok and pf_eligible:
        g10_st = "pass"
    gates["G10_throughput_budget"] = {
        "status": g10_st,
        "ledger_path": str(LEDGER_PATH).replace("\\", "/"),
        "budget_verification_path": str(BUDGET_VERIFICATION_PATH).replace("\\", "/"),
        "budget_eligibility_source": pf_meta.get("source"),
        "codex_verification_present": codex is not None,
        "verified_lower_bound_s": (codex or {}).get("verified_conservative_lower_bound_seconds"),
        "preflight_limit_exceeded_at_lower_bound": (codex or {}).get("preflight_limit_exceeded_even_at_lower_bound"),
        "training_eligible_codex": (codex or {}).get("training_eligible"),
        "exact_campaign_remaining_s": (codex or {}).get("exact_campaign_remaining_seconds"),
        "preflight_recorded_s": ledger.get("preflight_recorded_s"),
        "preflight_sublimit_s": PREFLIGHT_SUBLIMIT_S,
        "remaining_preflight_s": ledger.get("remaining_preflight_s"),
        "total_recorded_s": ledger.get("total_recorded_s"),
        "total_budget_s": TOTAL_BUDGET_S,
        "pacing_ms": "train 250 / eval 500 (approved default)",
        "ledger_note": "89k preflight estimate may overlap sessions; not reset",
        "budget_waiver_path": (waiver or {}).get("_path"),
        "budget_waiver_active": waiver is not None,
    }
    plan_ok = (repo / PLAN_PATH).is_file()
    review_ok = (repo / REVIEW_PATH).is_file()
    g11_path = repo / "reports/post_audit_training/g11_launch_materialization.json"
    g11_mat = build_g11_materialization(repo) if plan_ok else {}
    td = (g11_mat.get("train_crop_digest") or {}) if g11_mat else {}
    c0d = td.get("c0") or {}
    c1d = td.get("c1") or {}
    crop_ok = (
        not c0d.get("error")
        and not c1d.get("error")
        and c0d.get("tensor_sha256")
        and c1d.get("tensor_sha256")
        and td.get("identical_except_pos_weight") is True
    )
    g11_ok = (
        plan_ok
        and review_ok
        and g11_mat.get("only_pos_weight_differs") is True
        and bool((g11_mat.get("val_epoch_subset_120") or {}).get("sample_ids_sha256"))
        and crop_ok
    )
    if g11_path.parent.exists() or plan_ok:
        try:
            g11_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = g11_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(g11_mat, indent=2), encoding="utf-8")
            tmp.replace(g11_path)
        except OSError:
            pass
    gates["G11_two_run_plan"] = {
        "status": "pass" if g11_ok else ("partial" if plan_ok and review_ok else "fail"),
        "experiment_plan": str(PLAN_PATH),
        "artifact_sha256": sha256_file(repo / PLAN_PATH) if plan_ok else None,
        "materialization": str(g11_path.relative_to(repo)).replace("\\", "/") if g11_path.is_file() else None,
        "only_pos_weight_differs": g11_mat.get("only_pos_weight_differs"),
        "val_subset_120_sha256": (g11_mat.get("val_epoch_subset_120") or {}).get("sample_ids_sha256"),
        "all_386_fallback_documented": bool(g11_mat.get("all_386_val_fallback")),
    }

    hn = data_root() / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    launch_hashes = {
        "experiment_plan_sha256": sha256_file(repo / PLAN_PATH) if (repo / PLAN_PATH).is_file() else None,
        "campaign_module_sha256": sha256_file(repo / "ml/training/post_audit_campaign.py"),
        "train_entry_sha256": sha256_file(repo / TRAIN),
        "controller_sha256": sha256_file(repo / CONTROLLER),
        "hard_negative_index_sha256": sha256_file(hn) if hn.is_file() else None,
        "review_sha256": sha256_file(repo / REVIEW_PATH) if (repo / REVIEW_PATH).is_file() else None,
        "tested_sources_sha256": sha256_file(repo / "reports/post_audit_training/ml_tests_source_validation.json")
            if (repo / "reports/post_audit_training/ml_tests_source_validation.json").is_file() else None,
    }
    g12_st = "pass" if all(
        str((gates.get(legacy) or gates.get(gid) or {}).get("status", "")).lower() == "pass"
        for gid, legacy in GATE_SPECS
        if gid != "G12"
    ) else "fail"
    gates["G12_hash_match_launch"] = {
        "status": g12_st,
        "validator": "ml.training.post_audit_campaign.validate_launch",
    }

    all_pass = True
    for gid, legacy in GATE_SPECS:
        g = gates.get(legacy) or gates.get(gid) or {}
        if str(g.get("status", "")).lower() != "pass":
            all_pass = False
            break
    return {
        "schema_version": "preflight_v2",
        "updated_utc": local_now_iso(),
        "all_required_passed": all_pass,
        "authorization_source": str(REVIEW_PATH).replace("\\", "/"),
        "approved_run_ids": [
            "2026-12-02_control_pw_auto_seed42",
            "2026-12-02_pw30_seed42",
        ],
        "campaign_state": "PREFLIGHT_PASSED" if all_pass else "PREFLIGHT_INCOMPLETE",
        "gates": gates,
        "launch_hashes": launch_hashes,
        "experiments_root": "experiments/runs",
        "training_launched": False,
    }


def atomic_write_preflight(repo: Path, payload: dict) -> Path:
    path = repo / "reports/post_audit_training/preflight_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path
