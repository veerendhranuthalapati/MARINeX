"""Guarded campaign controller: validate preflight, spawn C0/C1, track state."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.training.post_audit_campaign import (  # noqa: E402
    LaunchRequest,
    RUN_ROOT,
    STATE_PATH,
    spawn_training,
    validate_launch,
)
from ml.training.retrain_runtime import alive  # noqa: E402


def data_root_from_env() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--launch", action="store_true", help="spawn detached trainer if preflight passes")
    ap.add_argument("--phase", choices=("C0", "C1"), default="C0")
    ap.add_argument("--run-id", default="")
    args = ap.parse_args()
    run_id = args.run_id or (
        "2026-12-02_control_pw_auto_seed42" if args.phase == "C0" else "2026-12-02_pw30_seed42"
    )
    req = LaunchRequest(run_id, RUN_ROOT, args.phase)
    verdict = validate_launch(req, repo_root=ROOT, pid_alive=alive)
    print(json.dumps({"allowed": verdict.allowed, "reasons": verdict.reasons}, indent=2))
    if args.validate_only:
        return 0 if verdict.allowed else verdict.exit_code
    if not verdict.allowed:
        return verdict.exit_code
    if not args.launch:
        print("validation OK; pass --launch to spawn trainer", flush=True)
        return 0
    try:
        info = spawn_training(req, ROOT, data_root=data_root_from_env(), verdict=verdict)
        print(json.dumps(info, indent=2))
        return 0
    except Exception as exc:
        print("launch refused:", exc, flush=True)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())