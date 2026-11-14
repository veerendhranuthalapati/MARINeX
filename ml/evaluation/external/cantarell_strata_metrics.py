"""Validation metrics stratified by train-fitted slick categories (eval only)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch

from ml.evaluation.external.cantarell2020 import CantarellSample, load_mask_binary, load_sar_uint8_vv
from ml.data.external.cantarell_slick_components import extract_components_from_mask
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts


def scene_stratum(mask: np.ndarray, thresholds: Dict[str, Any]) -> str:
    comps = extract_components_from_mask(mask, "scene")
    if not comps:
        return "negative"
    if any(c["area_px"] <= thresholds["small_area_px_max"] for c in comps):
        return "small_slick"
    if any(
        c["aspect_ratio"] >= thresholds["thin_aspect_min"] and c["area_px"] <= thresholds["thin_area_px_max"]
        for c in comps
    ):
        return "thin_slick"
    if float((mask > 0).mean()) >= thresholds.get("large_scene_fg_min", 0.05):
        return "large_slick"
    return "other"


@torch.no_grad()
def evaluate_with_strata(
    model: torch.nn.Module,
    samples: List[CantarellSample],
    device: torch.device,
    thresholds: Dict[str, Any],
    *,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    strata: Dict[str, Dict[str, float]] = {}
    per_image: List[Dict[str, Any]] = []

    for s in samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        raw_m = gt  # binary
        stratum = scene_stratum(raw_m, thresholds)
        prob = infer_scene_prob(model, img, device)
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        row = {"sample_id": s.sample_id, "stratum": stratum, **m, "pred_fg_fraction": float(pred.mean())}
        per_image.append(row)
        if stratum not in strata:
            strata[stratum] = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0, "n_images": 0}
        strata[stratum]["tp"] += c["tp"]
        strata[stratum]["fp"] += c["fp"]
        strata[stratum]["fn"] += c["fn"]
        strata[stratum]["tn"] += c["tn"]
        strata[stratum]["n_images"] += 1

    strata_out: Dict[str, Any] = {}
    for name, agg in strata.items():
        strata_out[name] = {
            **pixel_metrics_from_counts(agg["tp"], agg["fp"], agg["fn"], agg["tn"]),
            "n_images": int(agg["n_images"]),
        }
    return {"threshold": threshold, "per_image": per_image, "strata_micro": strata_out}
