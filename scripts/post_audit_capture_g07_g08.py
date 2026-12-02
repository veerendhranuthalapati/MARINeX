"""Capture G07/G08 gate evidence via bounded pytest / diagnostic runs."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/post_audit_training"


def _pytest_markers(test_path: str) -> dict:
    py = ROOT / ".venv312/Scripts/python.exe"
    proc = subprocess.run(
        [str(py), "-m", "pytest", test_path, "-q", "--tb=short"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    passed = proc.returncode == 0
    return {
        "passed": passed,
        "exit_code": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-2000:],
        "stderr_tail": (proc.stderr or "")[-1000:],
        "utc": datetime.now(timezone.utc).isoformat(),
    }


def capture_g07() -> Path:
    ev = _pytest_markers("ml/tests/test_post_audit_recovery.py")
    ev["gate"] = "G07_checkpoint_rng_recovery"
    path = REPORT / "g07_rng_recovery_evidence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    return path


def capture_g08() -> Path:
    py = ROOT / ".venv312/Scripts/python.exe"
    proc = subprocess.run(
        [
            str(py), "-u", str(ROOT / "scripts/real_s1_train.py"),
            "--new", "--experiment", "post_audit_g08_throwaway",
            "--device", "cpu", "--tiny", "--diagnostic-one-batch",
            "--batch-size", "2", "--accum", "1", "--no-amp", "--strict-oom",
            "--workers", "0", "--seed", "42",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=600,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}),
             "MARINEX_DATA_ROOT": __import__("os").environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")),
             "PYTHONPATH": str(ROOT)},
    )
    finite = "DIAGNOSTIC COMPLETE" in (proc.stdout or "") or proc.returncode == 0
    ev = {
        "passed": proc.returncode == 0 and finite,
        "exit_code": proc.returncode,
        "finite_gradients": finite,
        "gate": "G08_finite_grad_diagnostic",
        "stdout_tail": (proc.stdout or "")[-3000:],
        "stderr_tail": (proc.stderr or "")[-1500:],
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    path = REPORT / "g08_finite_grad_evidence.json"
    path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    return path


def main() -> int:
    g07 = capture_g07()
    g08 = capture_g08()
    print(json.dumps({"g07": str(g07), "g08": str(g08)}, indent=2))
    g07_ok = json.loads(g07.read_text())["passed"]
    g08_ok = json.loads(g08.read_text())["passed"]
    return 0 if g07_ok and g08_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())