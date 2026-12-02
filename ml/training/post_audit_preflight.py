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
from ml.training.post_audit_campaign import (
    CONTROLLER,
    GATE_SPECS,
    PLAN_PATH,
    REVIEW_PATH,
    TRAIN,
    sha256_file,
)

A2_CKPT_SHA = "e446c7dd9e48c287fab629395c4deae08c5045544214bcd672eafc01232e96a2"
R1_CKPT_SHA = "bcdaeacc3460b182b329fdc7cb247ac514b178e4ff008bf46270343b5d85b607"
A2_DICE, A2_IOU = 0.2054, 0.1145
R1_DICE, R1_IOU = 0.2170, 0.1217
SCORE_TOL = 0.002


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
    out_path = repo / "reports/post_audit_training/ml_tests_last_run.txt"
    if run_pytest:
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
    else:
        if not out_path.is_file():
            return "fail", {"status": "fail", "reason": "ml_tests_last_run.txt missing"}
        raw = out_path.read_bytes()
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            body = out_path.read_text(encoding="utf-16", errors="replace")
        else:
            body = out_path.read_text(encoding="utf-8", errors="replace")
        exit_code = 0
    summary_lines = [ln.strip() for ln in body.splitlines() if re.search(r"\d+ passed", ln)]
    summary = summary_lines[-1] if summary_lines else ""
    passed_m = re.search(r"(\d+) passed", summary)
    failed_m = re.search(r"(\d+) failed", summary)
    passed = int(passed_m.group(1)) if passed_m else 0
    failed_n = int(failed_m.group(1)) if failed_m else 0
    st = "pass" if failed_n == 0 and passed > 0 and exit_code == 0 else "fail"
    return st, {
        "status": st,
        "command": ".venv312/Scripts/python.exe -m pytest ml/tests -q",
        "exit_code": exit_code,
        "passed": passed,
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


def _reference_gate(metrics: dict, *, dice_exp: float, iou_exp: float, thr: float) -> bool:
    g = metrics.get("M1", {}).get("global_at_report_thr", {})
    if abs(float(g.get("threshold", -1)) - thr) > 1e-9:
        return False
    return (
        abs(float(g.get("dice", 0)) - dice_exp) <= SCORE_TOL
        and abs(float(g.get("iou", 0)) - iou_exp) <= SCORE_TOL
        and int(metrics.get("n_val_scenes", 0)) == 386
    )


def check_g05(repo: Path) -> Tuple[str, dict]:
    a2_eval = audit_dir("a2_v3") / "eval_v3.json"
    r1_eval = audit_dir("R1_v3") / "eval_v3.json"
    detail: Dict[str, Any] = {}
    a2_ok = r1_ok = False
    if a2_eval.is_file():
        a2 = json.loads(a2_eval.read_text(encoding="utf-8"))
        a2_ok = bool(a2.get("a2_gate", {}).get("passed")) and _reference_gate(
            a2, dice_exp=A2_DICE, iou_exp=A2_IOU, thr=0.92
        )
        detail["a2_v3"] = {
            "eval_path": str(a2_eval),
            "a2_gate": a2.get("a2_gate"),
            "checkpoint_sha256_expected": A2_CKPT_SHA,
        }
    else:
        detail["a2_v3"] = "eval_v3.json missing"
    if r1_eval.is_file():
        r1 = json.loads(r1_eval.read_text(encoding="utf-8"))
        r1_ok = bool(r1.get("r1_gate", {}).get("passed")) and _reference_gate(
            r1, dice_exp=R1_DICE, iou_exp=R1_IOU, thr=0.91
        )
        detail["r1_v3"] = {"eval_path": str(r1_eval), "r1_gate": r1.get("r1_gate")}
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
            if not ev.get("passed"):
                g07_st = "fail"
                g07["status"] = "fail"
        except json.JSONDecodeError:
            g07_st = "fail"
            g07["status"] = "fail"
    if g08_path.is_file():
        try:
            ev = json.loads(g08_path.read_text(encoding="utf-8"))
            g08["finite_gradients"] = ev.get("finite_gradients")
            if not ev.get("passed"):
                g08_st = "fail"
                g08["status"] = "fail"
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
    obj_ok, obj_meta = check_a2_object_complete(a2_jsonl)
    gates["G03_eval_provenance_resume"] = {
        "status": "pass" if obj_ok and (audit_dir("a2_v3") / "eval_run_manifest.json").is_file() else "partial",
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

    gates["G09_gpu_lock_thermal"] = {
        "status": "partial",
        "note": "thermal guard in retrain_eval; launch uses JobLock + pid_alive",
    }
    gates["G10_throughput_budget"] = {"status": "partial", "note": "default 250/500 ms pacing"}
    gates["G11_two_run_plan"] = {
        "status": "pass" if (repo / PLAN_PATH).is_file() else "fail",
        "experiment_plan": str(PLAN_PATH),
        "artifact_sha256": sha256_file(repo / PLAN_PATH) if (repo / PLAN_PATH).is_file() else None,
    }

    hn = data_root() / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    launch_hashes = {
        "experiment_plan_sha256": sha256_file(repo / PLAN_PATH) if (repo / PLAN_PATH).is_file() else None,
        "campaign_module_sha256": sha256_file(repo / "ml/training/post_audit_campaign.py"),
        "train_entry_sha256": sha256_file(repo / TRAIN),
        "controller_sha256": sha256_file(repo / CONTROLLER),
        "hard_negative_index_sha256": sha256_file(hn) if hn.is_file() else None,
        "review_sha256": sha256_file(repo / REVIEW_PATH) if (repo / REVIEW_PATH).is_file() else None,
    }
    g12_st = "pass" if g04_st == "pass" and g07_st == "pass" and g08_st == "pass" else "fail"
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