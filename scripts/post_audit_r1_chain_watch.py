"""CPU watcher: after R1 durable eval finishes, aggregate, regen preflight, rerun ml/tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))) / "_audit_2026-12-02"
R1_DIR = AUDIT / "R1_v3"
R1_EXPERIMENT = "v2_R1"
JSONL = R1_DIR / "per_scene.jsonl"
OUT = R1_DIR / "eval_v3.json"
LOCK = ROOT / "experiments/real_s1/.retrain_v2_gpu.lock"
LOG = R1_DIR / "chain_watch.log"
PY = ROOT / ".venv312/Scripts/python.exe"


def log(msg: str) -> None:
    R1_DIR.mkdir(parents=True, exist_ok=True)
    line = "[%s] %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(line, end="", flush=True)


def n_jsonl_lines() -> int:
    if not JSONL.is_file():
        return 0
    return sum(1 for ln in JSONL.open(encoding="utf-8") if ln.strip())


def lock_held() -> bool:
    return LOCK.is_file()


def run(argv: list) -> int:
    env = os.environ.copy()
    env["MARINEX_DATA_ROOT"] = str(AUDIT.parent)
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run([str(PY)] + argv, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if p.stdout:
        log(p.stdout[-500:])
    if p.returncode:
        log("FAIL rc=%d stderr=%s" % (p.returncode, (p.stderr or "")[-800:]))
    return p.returncode


def main() -> int:
    log("watch start R1 chain")
    from ml.training.post_audit_budget import budget_allows_preflight_gpu

    ok, ledger = budget_allows_preflight_gpu(ROOT)
    if not ok:
        log("preflight GPU budget blocked: %s" % ledger.get("remaining_preflight_s"))
        return 3
    while lock_held():
        log("waiting GPU lock lines=%d" % n_jsonl_lines())
        time.sleep(60)
    if OUT.is_file():
        log("eval_v3 already exists")
    elif n_jsonl_lines() >= 386:
        log("jsonl complete; aggregate")
        rc = run([
            "scripts/retrain_eval.py",
            "--aggregate-only",
            "--experiment", R1_EXPERIMENT,
            "--per-scene", str(JSONL),
            "--out", str(OUT),
            "--check-r1",
        ])
        if rc:
            log("aggregate failed; try object completion")
            run([
                "scripts/retrain_eval.py",
                "--complete-object-metrics",
                "--experiment", R1_EXPERIMENT,
                "--per-scene", str(JSONL),
                "--check-r1",
                "--device", "cuda",
            ])
            return 2
    else:
        log("R1 incomplete lines=%d (need 386 or running eval)" % n_jsonl_lines())
        return 1
    run(["scripts/post_audit_capture_g07_g08.py"])
    run(["-m", "pytest", "ml/tests", "-q", "--tb=no"])
    run(["scripts/post_audit_generate_preflight.py"])
    log("chain done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())