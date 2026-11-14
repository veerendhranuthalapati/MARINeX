"""Scene-level validation metrics (800x600 tiled inference)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ml.evaluation.external.cantarell2020 import CantarellSample, load_mask_binary, load_sar_uint8_vv
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.evaluation.metrics import compute_pixel_metrics, confusion_counts, pixel_metrics_from_counts


@torch.no_grad()
def evaluate_scenes(
    model: torch.nn.Module,
    samples: List[CantarellSample],
    device: torch.device,
    *,
    threshold: float = 0.50,
    watcher: Optional[Any] = None,
) -> Dict[str, Any]:
    """Micro + macro metrics over full-scene tiled inference."""
    per_image: List[Dict[str, Any]] = []
    tp = fp = fn = tn = 0.0
    prob_list: List[np.ndarray] = []
    gt_list: List[np.ndarray] = []

    model.eval()
    for s in samples:
        if watcher:
            watcher.check()
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
        tn += c["tn"]
        micro_i = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        extra = compute_pixel_metrics(gt, pred, y_prob=prob)
        per_image.append(
            {
                "sample_id": s.sample_id,
                "gt_fg_fraction": float(gt.mean()),
                "pred_fg_fraction": float(pred.mean()),
                "mean_probability": float(prob.mean()),
                "median_probability": float(np.median(prob)),
                **{k: micro_i[k] for k in ("precision", "recall", "dice", "iou", "false_positive_rate", "false_negative_rate")},
                "pr_auc": extra.get("pr_auc"),
            }
        )
        prob_list.append(prob.ravel())
        gt_list.append(gt.ravel())

    micro = pixel_metrics_from_counts(tp, fp, fn, tn)
    p_all = np.concatenate(prob_list)
    t_all = np.concatenate(gt_list)
    pr = compute_pixel_metrics(t_all, (p_all >= threshold).astype(np.uint8), y_prob=p_all)
    macro_dice = float(np.mean([r["dice"] for r in per_image])) if per_image else 0.0
    macro_iou = float(np.mean([r["iou"] for r in per_image])) if per_image else 0.0

    return {
        "threshold": threshold,
        "n_scenes": len(samples),
        "micro": {**micro, "pr_auc": pr.get("pr_auc"), "foreground_prevalence": float(t_all.mean())},
        "macro_dice": macro_dice,
        "macro_iou": macro_iou,
        "per_image": per_image,
        "mean_pred_fg_fraction": float(np.mean([r["pred_fg_fraction"] for r in per_image])) if per_image else 0.0,
        "mean_gt_fg_fraction": float(np.mean([r["gt_fg_fraction"] for r in per_image])) if per_image else 0.0,
    }
