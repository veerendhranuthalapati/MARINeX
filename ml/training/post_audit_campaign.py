"""Guarded launch validation and campaign state for post-audit C0/C1."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ml.training.retrain_runtime import alive, detached

APPROVED_IDS = frozenset({
    "2026-12-02_control_pw_auto_seed42",
    "2026-12-02_pw30_seed42",
})
RUN_ROOT = Path("experiments/runs")
PREFLIGHT_PATH = Path("reports/post_audit_training/preflight_results.json")
REVIEW_PATH = Path("reports/training_review_2026-12-02.json")
PLAN_PATH = Path("reports/post_audit_training/experiment_plan.json")
STATE_PATH = Path("reports/post_audit_training/campaign_state.json")
HOLD_MARKER = Path("experiments/real_s1/HOLD_BEFORE_R2")
GPU_LOCK = Path("experiments/real_s1/.retrain_v2_gpu.lock")
VENV = Path(".venv312/Scripts/python.exe")
TRAIN = Path("scripts/real_s1_train.py")
CONTROLLER = Path("scripts/post_audit_campaign_controller.py")

# Canonical gate id -> accepted legacy key prefixes in preflight JSON
GATE_SPECS: Tuple[Tuple[str, str], ...] = (
    ("G01", "G01_dataset_split"),
    ("G02", "G02_evaluator_numerics"),
    ("G03", "G03_eval_provenance_resume"),
    ("G04", "G04_ml_tests_full"),
    ("G05", "G05_reference_gates"),
    ("G06", "G06_baseline_m1_m6"),
    ("G07", "G07_checkpoint_rng_recovery"),
    ("G08", "G08_finite_grad_diagnostic"),
    ("G09", "G09_gpu_lock_thermal"),
    ("G10", "G10_throughput_budget"),
    ("G11", "G11_two_run_plan"),
    ("G12", "G12_hash_match_launch"),
)


def utcnow() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_gate(gates: dict, gate_id: str, legacy_prefix: str) -> dict:
    if gate_id in gates:
        return gates[gate_id]
    if legacy_prefix in gates:
        return gates[legacy_prefix]
    for k, v in gates.items():
        if k.startswith(gate_id + "_") or k == legacy_prefix:
            return v
    return {}


def gate_passes(gates: dict, gate_id: str, legacy_prefix: str) -> Tuple[bool, dict]:
    g = resolve_gate(gates, gate_id, legacy_prefix)
    st = str(g.get("status", "")).lower()
    return st == "pass", g


def validate_gate_evidence(g: dict, gate_id: str, root: Path) -> List[str]:
    """Optional per-gate artifact checks when status=pass."""
    errs: List[str] = []
    if g.get("artifact"):
        ap = root / str(g["artifact"])
        if not ap.is_file():
            errs.append("%s artifact missing: %s" % (gate_id, ap))
        elif g.get("artifact_sha256"):
            got = sha256_file(ap)
            if got.lower() != str(g["artifact_sha256"]).lower():
                errs.append("%s artifact hash mismatch" % gate_id)
    if g.get("exit_code") is not None and int(g["exit_code"]) != 0:
        errs.append("%s exit_code not zero" % gate_id)
    ev_path = g.get("evidence_path") or g.get("artifact")
    if ev_path and not (root / str(ev_path)).is_file():
        errs.append("%s evidence_path missing" % gate_id)
    return errs


@dataclass
class LaunchRequest:
    run_id: str
    experiments_root: Path
    phase: str  # "C0" | "C1"


@dataclass
class LaunchVerdict:
    allowed: bool
    reasons: List[str] = field(default_factory=list)
    exit_code: int = 0


def validate_preflight_document(pf: dict, root: Path) -> List[str]:
    reasons: List[str] = []
    if pf.get("schema_version") not in ("preflight_v1", "preflight_v2"):
        reasons.append("unsupported preflight schema")
    if not pf.get("all_required_passed") is True:
        reasons.append("all_required_passed is not true")
    gates = pf.get("gates") or {}
    for gid, legacy in GATE_SPECS:
        ok, g = gate_passes(gates, gid, legacy)
        if not ok:
            reasons.append("gate %s not pass (record=%s)" % (gid, g.get("status", "missing")))
            continue
        reasons.extend(validate_gate_evidence(g, gid, root))
    lh = pf.get("launch_hashes") or {}
    if lh.get("tested_sources_sha256"):
        from ml.training.post_audit_source_state import source_hashes
        binding_path = root / "reports/post_audit_training/ml_tests_source_validation.json"
        if not binding_path.is_file() or sha256_file(binding_path) != lh["tested_sources_sha256"]:
            reasons.append("tested source validation record changed or missing")
        else:
            bound = _load_json(binding_path)
            if bound.get("exit_code") != 0 or not bound.get("sources_unchanged_during_tests"):
                reasons.append("ML source validation did not pass")
            if bound.get("sources") != source_hashes(root):
                reasons.append("source changed after the full ML test run")
    hash_files = (
        ("experiment_plan_sha256", PLAN_PATH),
        ("campaign_module_sha256", Path("ml/training/post_audit_campaign.py")),
        ("train_entry_sha256", TRAIN),
        ("controller_sha256", CONTROLLER),
        ("review_sha256", REVIEW_PATH),
    )
    for key, rel in hash_files:
        if lh.get(key):
            fp = root / rel
            if not fp.is_file():
                reasons.append("%s source missing" % rel)
            elif sha256_file(fp).lower() != str(lh[key]).lower():
                reasons.append("%s hash mismatch" % key)
    if lh.get("hard_negative_index_sha256"):
        dr = os.environ.get("MARINEX_DATA_ROOT", "").strip() or str(Path.home() / "marinex_data")
        hn = Path(dr).expanduser() / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
        if not hn.is_file():
            reasons.append("hard-negative index missing under MARINEX_DATA_ROOT")
        elif sha256_file(hn).lower() != str(lh["hard_negative_index_sha256"]).lower():
            reasons.append("hard_negative_index hash mismatch")
    return reasons


def validate_launch(
    req: LaunchRequest,
    *,
    repo_root: Path,
    preflight_path: Path = PREFLIGHT_PATH,
    review_path: Path = REVIEW_PATH,
    pid_alive: Optional[Callable[[int], bool]] = None,
    allow_gpu_lock_holder: Optional[str] = None,
) -> LaunchVerdict:
    reasons: List[str] = []
    root = repo_root.resolve()
    try:
        pf = _load_json(root / preflight_path)
    except FileNotFoundError:
        reasons.append("preflight_results.json missing")
        pf = {}
    try:
        review = _load_json(root / review_path)
    except FileNotFoundError:
        reasons.append("training_review missing")
        review = {}

    auth = review.get("authorization") or {}
    if auth.get("mode") != "CONDITIONAL_EXECUTION":
        reasons.append("review authorization is not CONDITIONAL_EXECUTION")
    if req.run_id not in APPROVED_IDS:
        reasons.append("run_id not approved")
    reasons.extend(validate_preflight_document(pf, root))
    exp_root = str(pf.get("experiments_root") or "experiments/runs").replace("\\", "/")
    if req.experiments_root.as_posix() != exp_root:
        reasons.append("experiments_root mismatch vs preflight")

    if not (root / HOLD_MARKER).is_file():
        reasons.append("HOLD_BEFORE_R2 missing")

    if (root / PLAN_PATH).is_file():
        plan = _load_json(root / PLAN_PATH)
        c0 = ((plan.get("candidates") or {}).get("C0") or {}).get("experiment_id")
        if c0 and c0 != "2026-12-02_control_pw_auto_seed42":
            reasons.append("experiment_plan C0 id mismatch")

    run_dir = (root / req.experiments_root / req.run_id)
    if (run_dir / "STOP").is_file() or (run_dir / "STOP_QUEUE").is_file():
        reasons.append("manual STOP for %s" % req.run_id)

    from ml.training.post_audit_budget import budget_allows_training

    ok_budget, ledger = budget_allows_training(root)
    if not ok_budget:
        if ledger.get("source") == "user_budget_waiver":
            pass
        elif ledger.get("source") == "codex_verification" and ledger.get("training_eligible") is False:
            reasons.append(
                "Codex time_budget_verification: training_eligible=false (preflight lower bound exceeded 8h)"
            )
        else:
            reasons.append(
                "campaign GPU wall budget exhausted or insufficient (ledger estimate remaining %.0fs)"
                % float(ledger.get("remaining_total_s", 0))
            )

    if req.phase == "C1":
        c0_id = "2026-12-02_control_pw_auto_seed42"
        if not (root / req.experiments_root / c0_id / "DONE").is_file():
            reasons.append("C0 not DONE")
        c0_eval = root / "reports/post_audit_training/c0_full_val_eval.json"
        if not c0_eval.is_file():
            reasons.append("C0 full-VAL eval artifact missing")
        else:
            ev = _load_json(c0_eval)
            if not ev.get("complete"):
                reasons.append("C0 evaluation incomplete")

    checker = pid_alive or alive
    if (root / GPU_LOCK).is_file():
        try:
            lock = _load_json(root / GPU_LOCK)
            pid = int(lock.get("pid") or 0)
            job = str(lock.get("job") or "")
            if pid and checker(pid):
                if allow_gpu_lock_holder and allow_gpu_lock_holder in job:
                    pass
                else:
                    reasons.append("GPU lock held by live pid %d (%s)" % (pid, job))
        except (json.JSONDecodeError, ValueError, TypeError):
            reasons.append("GPU lock unreadable")

    if reasons:
        return LaunchVerdict(False, reasons, exit_code=77)
    return LaunchVerdict(True, [], exit_code=0)


def c0_train_argv(root: Path, hardneg: Path) -> List[str]:
    return [
        str(root / VENV), "-u", str(root / TRAIN),
        "--experiments-root", str(RUN_ROOT),
        "--experiment", "2026-12-02_control_pw_auto_seed42",
        "--new", "--campaign-v2", "--campaign-rng-checkpoint", "--strict-oom",
        "--epochs", "30", "--min-epochs-before-stop", "12", "--patience", "6",
        "--batch-size", "2", "--accum", "1", "--no-amp",
        "--workers", "0", "--crops", "4", "--tile", "256",
        "--base-features", "32", "--lr", "0.001", "--seed", "42",
        "--positive-fraction", "0.5",
        "--hard-negative-index", str(hardneg),
        "--hard-negative-fraction", "0.5",
        "--worker-seed-fix",
        "--selection", "full_val",
        # Full 386-scene VAL every epoch for official selection (Stage C; no 120-scene subset).
        "--max-pos-weight", "0", "--pos-weight", "-1",
        "--dice-mode", "per_sample", "--brightness-db", "0",
        "--eval-chunk-size", "4", "--eval-sync-every", "2",
        "--train-cooldown-ms", "250", "--eval-cooldown-ms", "500",
    ]


def c1_train_argv(root: Path, hardneg: Path) -> List[str]:
    args = c0_train_argv(root, hardneg)
    idx = args.index("--experiment")
    args[idx + 1] = "2026-12-02_pw30_seed42"
    pw = args.index("--pos-weight")
    args[pw + 1] = "30"
    return args


def spawn_training(
    req: LaunchRequest,
    repo_root: Path,
    *,
    data_root: Path,
    verdict: LaunchVerdict,
) -> dict:
    root = repo_root.resolve()
    fresh = validate_launch(req, repo_root=root)
    if not fresh.allowed:
        raise RuntimeError("launch revalidation refused: %s" % fresh.reasons)
    if not verdict.allowed:
        raise RuntimeError("refusing spawn: %s" % verdict.reasons)
    run_dir = root / req.experiments_root / req.run_id
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    hardneg = data_root / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    if not hardneg.is_file():
        raise FileNotFoundError(str(hardneg))
    argv = c0_train_argv(root, hardneg) if req.phase == "C0" else c1_train_argv(root, hardneg)
    log_path = logs / "train_stdout.log"
    env = os.environ.copy()
    env["MARINEX_DATA_ROOT"] = str(data_root)
    env["PYTHONPATH"] = str(root)
    env["PYTHONUNBUFFERED"] = "1"
    proc = detached(argv, log_path, cwd=str(root), env=env)
    (logs / "train.pid").write_text(str(proc.pid), encoding="ascii")
    atomic_write_json(run_dir / "attempt_1.spawn.json", {"command": argv, "spawned_utc": utcnow()})
    state = {
        "phase": "%s_TRAINING" % req.phase,
        "run_id": req.run_id,
        "pid": proc.pid,
        "log": str(log_path),
        "command": argv,
        "spawned_utc": utcnow(),
    }
    atomic_write_json(root / STATE_PATH, state)
    return state


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
