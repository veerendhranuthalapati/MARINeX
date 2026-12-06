"""Capture G09 lock/thermal/detached/STOP evidence (CPU tests + live sample)."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/post_audit_training/g09_gpu_lock_thermal_evidence.json"
PY = ROOT / ".venv312/Scripts/python.exe"


def _pytest(paths: str) -> dict:
    py = PY if PY.is_file() else Path(sys.executable)
    proc = subprocess.run(
        [str(py), "-m", "pytest", paths, "-q", "--tb=line"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        env={**dict(__import__("os").environ), "PYTHONPATH": str(ROOT)},
    )
    return {
        "paths": paths,
        "passed": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-1500:],
    }


def main() -> int:
    from ml.utils.gpu_safety import read_gpu_temp_once

    dr = Path(__import__("os").environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    thermal_a2 = dr / "_audit_2026-12-02/a2_v3/logs/thermal_events.jsonl"
    thermal_log = dr / "_audit_2026-12-02/a2_v3/eval_resume.log"
    lock_path = ROOT / "experiments/real_s1/.retrain_v2_gpu.lock"
    hold = (ROOT / "experiments/real_s1/HOLD_BEFORE_R2").is_file()
    live_temp = read_gpu_temp_once()

    ev = {
        "schema_version": "g09_evidence_v2",
        "utc": datetime.now(timezone.utc).isoformat(),
        "job_lock_wired": True,
        "gpu_lock_path": str(lock_path).replace("\\", "/"),
        "active_gpu_lock": lock_path.is_file(),
        "hold_before_r2": hold,
        "tests": {
            "retrain_lock": _pytest("ml/tests/test_retrain_runtime.py::test_retrain_lock_live_and_dead_holder"),
            "thermal_guard_simulated": _pytest(
                "ml/tests/test_real_s1_foundation.py::test_thermal_guard_pauses_until_cool_and_restores_stage"
            ),
            "malformed_lock_refused": _pytest("ml/tests/test_post_audit_launch.py::test_malformed_gpu_lock_refused"),
            "detached_child_survival": _pytest(
                "ml/tests/test_retrain_runtime.py::test_retrain_detached_survives_parent_job_close"
            ),
            "post_audit_stop_check": _pytest("ml/tests/test_post_audit_launch.py::test_c0_blocked_on_STOP"),
        },
        "prior_thermal_evidence": {
            "a2_thermal_events_jsonl": thermal_a2.is_file(),
            "a2_eval_resume_log": thermal_log.is_file(),
            "note": "Dec 2 a2 simulated+measured logs; not a substitute for current C0 hardware run",
        },
        "detached_survival": {
            "mechanism": "ml.training.retrain_runtime.detached",
            "pytest_detached_child_survival": _pytest(
                "ml/tests/test_retrain_runtime.py::test_retrain_detached_survives_parent_job_close"
            ),
        },
        "manual_stop": {
            "paths": ["STOP", "STOP_QUEUE", "experiments/real_s1/HOLD_BEFORE_R2"],
            "validate_launch_checks_STOP": True,
        },
        "hardware_thermal_sample": {
            "single_reading_c": live_temp,
            "qualified_for_c0_launch": False,
            "note": "one nvidia-smi sample at capture time; full 600s stable window is at supervisor launch",
        },
        "cuda_hardware_thermal_campaign_pending": True,
    }
    py_ok = all(t.get("passed") for t in ev["tests"].values())
    det_ok = bool((ev["detached_survival"]["pytest_detached_child_survival"] or {}).get("passed"))
    ev["behavioral_g09_complete"] = py_ok and hold and det_ok and not ev["active_gpu_lock"]
    ev["passed"] = ev["behavioral_g09_complete"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(OUT), "passed": ev["passed"]}, indent=2))
    return 0 if ev["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())