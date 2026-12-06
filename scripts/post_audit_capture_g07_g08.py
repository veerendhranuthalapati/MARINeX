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
    if not py.is_file():
        py = Path(sys.executable)
    proc = subprocess.run(
        [str(py), "-m", "pytest", test_path, "-q", "--tb=short"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        env={**dict(__import__("os").environ), "PYTHONPATH": str(ROOT)},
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
    py = ROOT / ".venv312/Scripts/python.exe"
    if not py.is_file():
        py = Path(sys.executable)
    import os

    sys.path.insert(0, str(ROOT))
    from ml.training.post_audit_g07_core import run_g07_production_probe

    data_root = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    probe = run_g07_production_probe(
        ROOT, data_root, ROOT / "experiments/post_audit_g07_throwaway", max_batches=3, interrupt_after=1
    )
    unit = _pytest_markers("ml/tests/test_post_audit_g07_behavioral.py")
    ev = {**unit, **probe}
    ev["behavioral_g07_complete"] = bool(probe.get("ok")) and bool(unit.get("passed"))
    ev["gate"] = "G07_checkpoint_rng_recovery"
    ev["tests"] = [
        "uninterrupted_vs_interrupted_resume_equivalent",
        "incompatible_experiment_refused",
        "legacy_checkpoint_without_rng_still_loads",
    ]
    path = REPORT / "g07_rng_recovery_evidence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    return path


def capture_g08() -> Path:
    py = ROOT / ".venv312/Scripts/python.exe"
    if not py.is_file():
        py = Path(sys.executable)
    import os

    sys.path.insert(0, str(ROOT))
    from ml.training.post_audit_g08_probe import run_bounded_cpu_probe

    data_root = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    probe = run_bounded_cpu_probe(ROOT, data_root, max_updates=40, max_active_s=900.0)
    ev = {
        "passed": bool(probe.get("ok")),
        "behavioral_g08_complete": bool(
            probe.get("ok")
            and probe.get("finite_loss")
            and probe.get("finite_grad_norm")
        ),
        "probe": probe,
        "finite_loss": probe.get("finite_loss"),
        "finite_grad_norm": probe.get("finite_grad_norm"),
        "strict_oom_refusal_cuda": "pending",
        "updates_run": probe.get("updates"),
        "gate": "G08_finite_grad_diagnostic",
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    path = REPORT / "g08_finite_grad_evidence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    return path


def main() -> int:
    g07 = capture_g07()
    g08 = capture_g08()
    print(json.dumps({"g07": str(g07), "g08": str(g08)}, indent=2))
    g07_ok = json.loads(g07.read_text())["behavioral_g07_complete"]
    g08_ok = json.loads(g08.read_text())["behavioral_g08_complete"]
    return 0 if g07_ok and g08_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())