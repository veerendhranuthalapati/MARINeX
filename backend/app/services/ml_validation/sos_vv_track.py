"""Read-only SOS VV Phase 0.9 training status from on-disk experiment artifacts."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42"
LATCH = ROOT / "artifacts" / "ml_v2" / "thermal_emergency_latch.json"
POLICY_PATH = ROOT / "configs" / "gpu_safety.yaml"


def _read_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _tail_jsonl(path: Path, n: int = 5) -> List[dict]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    out: List[dict] = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _tail_text(path: Path, n: int = 12) -> List[str]:
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]


def _gpu_telemetry() -> Optional[Dict[str, float]]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        parts = [p.strip() for p in out.stdout.strip().split(",")]
        if len(parts) < 4:
            return None
        return {
            "temp_c": float(parts[0]),
            "util_pct": float(parts[1]),
            "mem_used_mib": float(parts[2]),
            "mem_total_mib": float(parts[3]),
        }
    except Exception:  # noqa: BLE001
        return None


def _thermal_ui_state(active: bool, paused: Optional[bool], latched: bool, temp: Optional[float]) -> str:
    if latched:
        return "EMERGENCY_STOP"
    if paused:
        return "PAUSED"
    if active:
        return "RUNNING"
    if temp is not None and temp <= 80:
        return "READY"
    return "HOLD"


def sos_vv_track_status() -> Dict[str, Any]:
    """Phase 0.9 experiment telemetry for the product UI (no fabricated metrics)."""
    gpu = _gpu_telemetry()
    thermal_state = _read_json(EXP / "thermal_state.json") or {}
    history = _read_json(EXP / "epoch_history.json") or []
    last_epoch: Optional[dict] = history[-1] if isinstance(history, list) and history else None
    cfg = _read_json(EXP / "config.json") or {}
    cuda_smoke = _read_json(EXP / "cuda_smoke.json")
    result = _read_json(EXP / "training_result.json")
    preflight = _read_json(EXP / "preflight.json")
    lock = EXP / "training.lock"
    ckpt_last = EXP / "checkpoints" / "checkpoint_last.pt"
    ckpt_best = EXP / "checkpoints" / "checkpoint_best.pt"
    latched = LATCH.is_file()

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "SOS_VV_BASELINE_SEED42",
        "experiment_path": str(EXP.relative_to(ROOT)).replace("\\", "/"),
        "scope": "PATCH_LEVEL_SOS_VALIDATION",
        "ui_route": "/model-intelligence",
        "policy_file": str(POLICY_PATH.relative_to(ROOT)).replace("\\", "/"),
        "training_active": lock.is_file(),
        "thermal_emergency_latched": latched,
        "thermal_latch": _read_json(LATCH) if latched else None,
        "thermal_state": thermal_state,
        "thermal_state_label": _thermal_ui_state(
            lock.is_file(),
            thermal_state.get("paused"),
            latched,
            gpu.get("temp_c") if gpu else None,
        ),
        "gpu": gpu,
        "cuda_smoke_passed": bool(cuda_smoke.get("passed")) if isinstance(cuda_smoke, dict) else None,
        "cuda_smoke": {k: cuda_smoke[k] for k in ("exit_code", "duration_s", "passed") if isinstance(cuda_smoke, dict) and k in cuda_smoke},
        "max_epochs": cfg.get("max_epochs", 30),
        "epochs_completed": len(history) if isinstance(history, list) else 0,
        "last_epoch": last_epoch,
        "best_epoch_hint": result.get("best_epoch") if isinstance(result, dict) else None,
        "training_result": result,
        "preflight_snapshot": preflight,
        "checkpoint_last_mtime": ckpt_last.stat().st_mtime if ckpt_last.is_file() else None,
        "checkpoint_best_mtime": ckpt_best.stat().st_mtime if ckpt_best.is_file() else None,
        "thermal_events_tail": _tail_jsonl(EXP / "thermal_events.jsonl", 8),
        "launcher_log_tail": _tail_text(EXP / "launcher.log", 15),
        "disclaimer": "Metrics are from disk logs only; production dual-pol model unchanged.",
    }
