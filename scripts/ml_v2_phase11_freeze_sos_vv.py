"""
Phase 0.11 — Freeze SOS VV experimental release manifest (read-only on checkpoints).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import MASK_POLICY_VERSION, load_sos_pairs
from ml.inference.sos_vv import MODEL_ID, MODEL_VERSION, CHECKPOINT_SHA256, default_checkpoint_path
from ml.models.registry import build_model

EXP = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42"
CKPT_BEST = EXP / "checkpoints" / "checkpoint_best.pt"
CKPT_LAST = EXP / "checkpoints" / "checkpoint_last.pt"
ARTIFACT_MANIFEST = ROOT / "artifacts" / "ml_v2" / "sos_vv_baseline_seed42_release_manifest.json"
EXP_MANIFEST = EXP / "model_release_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thermal_reconcile(events_path: Path) -> Dict[str, Any]:
    if not events_path.is_file():
        return {"error": "missing thermal_events.jsonl"}
    lines = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    from datetime import datetime

    pause_open: Optional[datetime] = None
    pause_seconds = 0.0
    max_t = 0.0
    emergencies: List[dict] = []
    for ev in lines:
        tc = ev.get("temp_c")
        if tc is not None:
            max_t = max(max_t, float(tc))
        if ev.get("event") == "emergency_stop":
            emergencies.append(ev)
        ts_s = ev.get("ts")
        if not ts_s:
            continue
        ts = datetime.fromisoformat(ts_s.replace("Z", "+00:00"))
        if ev.get("event") == "pause_start":
            pause_open = ts
        elif ev.get("event") == "resume" and pause_open:
            pause_seconds += max((ts - pause_open).total_seconds(), 0.0)
            pause_open = None
    pause_starts = sum(1 for e in lines if e.get("event") == "pause_start")
    resumes = sum(1 for e in lines if e.get("event") == "resume")
    return {
        "n_events": len(lines),
        "pause_start_count": pause_starts,
        "resume_count": resumes,
        "emergency_stop_count": len(emergencies),
        "max_temp_c": max_t,
        "reached_90c": max_t >= 90 or any((e.get("temp_c") or 0) >= 90 for e in emergencies),
        "cumulative_pause_interval_seconds": round(pause_seconds, 1),
        "cumulative_pause_interval_hours": round(pause_seconds / 3600.0, 2),
        "emergency_events_summary": [
            {"ts": e.get("ts"), "temp_c": e.get("temp_c"), "detail": e.get("detail")} for e in emergencies
        ],
    }


def build_manifest() -> Dict[str, Any]:
    cfg = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
    train_result = json.loads((EXP / "training_result.json").read_text(encoding="utf-8"))
    mcfg = cfg["model"]
    state = torch.load(CKPT_BEST, map_location="cpu", weights_only=False)
    model = build_model(mcfg["name"], in_channels=mcfg["in_channels"], num_classes=1, base_features=mcfg["base_features"])
    model.load_state_dict(state["model"])
    param_count = sum(p.numel() for p in model.parameters())

    best_sha = sha256_file(CKPT_BEST)
    last_sha = sha256_file(CKPT_LAST)
    if best_sha != CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint_best SHA mismatch: {best_sha}")

    train_pairs = load_sos_pairs("train")
    val_pairs = load_sos_pairs("val")

    manifest: Dict[str, Any] = {
        "release_id": MODEL_VERSION,
        "model_id": MODEL_ID,
        "status": "EXPERIMENTAL_FROZEN",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "immutable": True,
        "checkpoint": {
            "path_relative": "experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt",
            "sha256": best_sha,
            "selected_epoch": 3,
            "last_checkpoint_sha256": last_sha,
            "do_not_overwrite": True,
        },
        "architecture": mcfg,
        "parameter_count": param_count,
        "training": {
            "seed": cfg["seed"],
            "experiment_id": cfg["experiment_id"],
            "loss": cfg["loss"],
            "evaluation_scope": cfg["evaluation_scope"],
        },
        "preprocessing_contract": {
            "input_dtype": "uint8",
            "spatial_size": [256, 256],
            "normalisation": "divide_by_255",
            "rgb_collapse_to_vv": True,
            "no_sigma0_db": True,
            "no_dual_pol_fabrication": True,
        },
        "mask_policy_version": MASK_POLICY_VERSION,
        "dataset_provenance": {
            "corpus": "deep_sar_sos/extracted",
            "sensor": "sentinel",
            "train_patch_count": len(train_pairs),
            "val_patch_count": len(val_pairs),
            "env_root": "MARINEX_DATA_ROOT",
        },
        "validation_metrics_epoch_3_threshold_0_5": {
            "val_loss": train_result["best_val_loss"],
            "dice": 0.7822,
            "iou": 0.6423,
            "precision": 0.7190,
            "recall": 0.8575,
            "pr_auc": 0.8524,
        },
        "default_inference_threshold": 0.50,
        "phase_reports": [
            "docs/ML_V2_PHASE09_TRAINING_REPORT.md",
            "docs/ML_V2_PHASE010_EVALUATION_REPORT.md",
            "docs/ML_V2_PHASE011_INFERENCE_REPORT.md",
        ],
        "thermal_audit_reconciled": thermal_reconcile(EXP / "thermal_events.jsonl"),
    }
    return manifest


def main() -> int:
    ARTIFACT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    payload = json.dumps(manifest, indent=2)
    for path in (ARTIFACT_MANIFEST, EXP_MANIFEST):
        if path.is_file():
            existing = path.read_text(encoding="utf-8")
            if existing.strip() == payload.strip():
                print(f"unchanged {path}")
                continue
        path.write_text(payload, encoding="utf-8")
        print(f"wrote {path}")
    print("checkpoint sha256", manifest["checkpoint"]["sha256"])
    print("parameter_count", manifest["parameter_count"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
