"""Read-only REAL_S1 training track status for the API (no fabricated metrics)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
EXP_ROOT = ROOT / "experiments" / "real_s1"
REPORTS = ROOT / "reports"

_DONE = re.compile(r"^DONE in (.+)$")
_EPOCH_DONE = re.compile(r"^epoch (\d+)/")


def _tail_training_status(log_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"log_exists": True, "done_line": None, "last_epoch": None}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for line in reversed(text.splitlines()):
        if out["done_line"] is None:
            m = _DONE.match(line.strip())
            if m:
                out["done_line"] = line.strip()
        if out["last_epoch"] is None:
            m2 = _EPOCH_DONE.match(line.strip())
            if m2:
                out["last_epoch"] = int(m2.group(1))
        if out["done_line"] and out["last_epoch"]:
            break
    return out


def _eval_summary(experiment_id: str) -> Optional[Dict[str, Any]]:
    for stem in ("checkpoint_best", "checkpoint_last"):
        path = REPORTS / "real_s1_eval" / experiment_id / stem / "summary.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        rep = data.get("at_report_threshold") or {}
        op = data.get("operating_point_global") or {}
        return {
            "eval_source": str(path.relative_to(ROOT)).replace("\\", "/"),
            "protocol": data.get("protocol"),
            "n_scenes": data.get("n_scenes"),
            "ap_grid_global": data.get("ap_grid_global"),
            "global_precision_at_report": (rep.get("global") or {}).get("precision"),
            "lookalike_pixel_fpr": rep.get("lookalike_pixel_fpr"),
            "precision_target_reachable": op.get("reachable"),
        }
    return None


def probe_experiment(experiment_id: str) -> Dict[str, Any]:
    d = EXP_ROOT / experiment_id
    rec: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "directory_present": d.is_dir(),
        "role": None,
    }
    if not d.is_dir():
        return rec
    cfg = d / "config.yaml"
    rec["config_present"] = cfg.exists()
    log = d / "logs" / "training.log"
    if log.exists():
        rec.update(_tail_training_status(log))
    else:
        rec["log_exists"] = False
    ev = _eval_summary(experiment_id)
    if ev:
        rec["full_val_eval"] = ev
    return rec


def real_s1_track_status() -> Dict[str, Any]:
    """Surface on-disk REAL_S1 experiment state for the product UI."""
    tracked = [
        ("full_20261105_slow_seed42", "frozen_baseline_segmentation"),
        ("20261105_a2_hardneg_seed42", "hard_negative_pilot"),
        ("a4_cropweight_20261106_seed42", "pos_weight_ablation"),
        ("a5_brightness_20261107_seed42", "brightness_ablation_rejected"),
    ]
    experiments: List[Dict[str, Any]] = []
    for eid, role in tracked:
        row = probe_experiment(eid)
        row["role"] = role
        experiments.append(row)

    production_note = {
        "frozen_synthetic_production": "models/best_model/marinex_unet_v1.pt",
        "real_s1_in_production_api": False,
        "comparison_policy": (
            "Synthetic frozen-test metrics and REAL_S1 full-VAL metrics are different "
            "benchmarks; never present them as directly comparable."
        ),
    }
    pending_gt = {
        "multi_class_lookalike_masks": "PENDING — awaiting dataset with pixel look-alike ground truth",
        "channel_order_verified": False,
    }
    return {
        "dataset": "REAL_S1_V1",
        "production_note": production_note,
        "pending_science": pending_gt,
        "experiments": experiments,
        "demo_cases_available": [
            "case_a_high_confidence",
            "case_b_low_confidence",
            "case_c_multi_candidate",
            "case_d_no_candidate",
            "incident_complete",
        ],
    }
