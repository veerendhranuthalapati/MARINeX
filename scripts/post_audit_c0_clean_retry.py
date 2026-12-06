"""Archive/re-home failed artifacts, then spawn final supervisor --clean-new (attempt 3)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.training.post_audit_c0_attempts import (
    archive_failed_run,
    load_registry,
    relocate_active_tree_into_snapshot,
    save_registry,
)
from ml.training.retrain_runtime import detached
from ml.utils.gpu_safety import read_gpu_temp_once

RUN_ID = "2026-12-02_control_pw_auto_seed42"
SNAPSHOT = "20261204_003752_ist_thermal_emergency90_pid41020"


def _seed_registry() -> None:
    reg = load_registry(ROOT)
    if len(reg.get("attempts") or []) >= 2:
        return
    reg["attempts"] = [
        {
            "n": 1,
            "kind": "prelaunch_container",
            "outcome": "failed",
            "utc": "2026-12-04T00:33:00+05:30",
            "detail": {"reason": "campaign_v2 partial missing logs/ in allowlist"},
        },
        {
            "n": 2,
            "kind": "gpu_trainer",
            "outcome": "thermal_emergency_90C",
            "utc": "2026-12-04T00:37:52+05:30",
            "detail": {"pid": 41020, "exit_code": 3, "global_step": 1, "checkpoint_last": False},
        },
    ]
    reg["attempts_used"] = 2
    reg["attempts_remaining"] = 1
    reg["auto_restart_disabled"] = False
    save_registry(ROOT, reg)


def main() -> int:
    _seed_registry()
    run_dir = ROOT / "experiments/runs" / RUN_ID
    manifest = run_dir / "failed_attempts" / SNAPSHOT / "ARCHIVE_MANIFEST.json"
    if not manifest.is_file():
        archive_failed_run(ROOT, RUN_ID, snapshot_name=SNAPSHOT)
    relocate_active_tree_into_snapshot(run_dir, SNAPSHOT)
    print(
        json.dumps(
            {"gpu_temp_c": read_gpu_temp_once(), "registry": load_registry(ROOT), "archive": str(manifest)},
            indent=2,
        )
    )
    sup_py = ROOT / ".venv312/Scripts/python.exe"
    cmd = [str(sup_py), "-u", str(ROOT / "scripts/post_audit_c0_supervisor.py"), "--clean-new"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env.setdefault("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    proc = detached(cmd, run_dir / "logs/supervisor_stdout.log", cwd=str(ROOT), env=env)
    print("supervisor_pid", proc.pid, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())