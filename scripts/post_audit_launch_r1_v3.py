"""Launch approved R1_v3 durable eval (G05) with budget + checkpoint guards."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv312/Scripts/python.exe"
AUDIT = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))) / "_audit_2026-12-02" / "R1_v3"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from ml.training.post_audit_budget import budget_allows_training, load_budget_verification
    from ml.training.post_audit_reference import R1_CHECKPOINT_SHA, R1_EXPERIMENT_ID, verify_reference_checkpoint

    vf = load_budget_verification(ROOT)
    ok, meta = budget_allows_training(ROOT)
    if not ok:
        print(json.dumps({
            "refused": True,
            "reason": "training_eligible_false_or_budget",
            "codex_decision": (vf or {}).get("decision"),
            "meta": meta,
            "next_step": "Codex/user budget addendum or time_budget_verification update with training_eligible:true",
        }, indent=2))
        return 77

    v = verify_reference_checkpoint(R1_EXPERIMENT_ID, R1_CHECKPOINT_SHA)
    if not v.get("ok"):
        print(json.dumps({"refused": True, "checkpoint": v}, indent=2))
        return 78

    lock = ROOT / "experiments/real_s1/.retrain_v2_gpu.lock"
    if lock.is_file():
        print(json.dumps({"refused": True, "reason": "gpu_lock_held", "lock": lock.read_text(encoding="utf-8")[:500]}, indent=2))
        return 79

    AUDIT.mkdir(parents=True, exist_ok=True)
    jsonl = AUDIT / "per_scene.jsonl"
    out = AUDIT / "eval_v3.json"
    log = AUDIT / "eval_durable.log"
    argv = [
        str(PY), "-u", str(ROOT / "scripts/retrain_eval.py"),
        "--durable",
        "--experiment", R1_EXPERIMENT_ID,
        "--check-r1",
        "--device", "cuda",
        "--out", str(out),
        "--per-scene", str(jsonl),
        "--checkpoint", "checkpoint_best.pt",
    ]
    env = os.environ.copy()
    env["MARINEX_DATA_ROOT"] = str(AUDIT.parent.parent)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    print(json.dumps({"launch": argv, "log": str(log)}, indent=2), flush=True)
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(argv, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    (AUDIT / "eval.pid").write_text(str(proc.pid), encoding="ascii")
    print("pid=%d" % proc.pid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())