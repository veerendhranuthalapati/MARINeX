"""Run GPU safety configuration tests before overnight launch."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "ml/tests/test_real_s1_round1.py::test_gpu_safety_config_is_conservative_and_cannot_be_loosened",
        "ml/tests/test_real_s1_round1.py::test_gpu_safety_watcher_pauses_resumes_and_stops",
        "ml/tests/test_gpu_safety_overnight.py",
        "-q",
    ]
    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        return rc
    from ml.utils.gpu_safety import load_policy

    p = load_policy()
    assert (p.pause_c, p.resume_c, p.emergency_stop_c) == (86, 80, 90)
    print("OK: central policy 86/80/90, launch_stable=%ss resume_stable=%ss max_pause=%ss"
          % (p.launch_stable_s, p.resume_stable_s, p.max_pause_s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
