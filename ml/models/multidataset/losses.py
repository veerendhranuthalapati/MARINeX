"""Task losses that are omitted when the annotation is absent.

A missing mask is not a tensor of zeros. A CSIRO batch therefore cannot
contribute segmentation loss, and a DARTIS box batch cannot contribute a
pixel-mask loss.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from ml.losses.segmentation_losses import BCEDiceLoss
from ml.models.multidataset.detection import box_detection_loss
from ml.models.multidataset.mil import mil_bce_loss
from ml.models.research.output_contract import ModelOutputContract


def _masked_bce_dice(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """BCE+Dice on pixels where ``valid`` is true. Invalid pixels are not negative labels."""
    logit = logits[:, 0]
    tgt = target[:, 0]
    mask = valid[:, 0] > 0.5
    if int(mask.sum()) == 0:
        return logits.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(logit[mask], tgt[mask])
    probs = torch.sigmoid(logit) * mask
    tgt_m = tgt * mask
    inter = (probs * tgt_m).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + tgt_m.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


class TaskLossWeights:
    def __init__(self, segmentation: float = 1.0, scene: float = 0.2, mil: float = 0.2, detection: float = 0.2):
        self.segmentation = float(segmentation)
        self.scene = float(scene)
        self.mil = float(mil)
        self.detection = float(detection)


def task_losses(
    outputs: ModelOutputContract,
    batch: Dict[str, object],
    *,
    seg_loss: torch.nn.Module | None = None,
    weights: TaskLossWeights | None = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    weights = weights or TaskLossWeights()
    seg_loss = seg_loss or BCEDiceLoss(pos_weight=1.0)
    device = batch["image"].device
    total = torch.zeros((), device=device)
    parts: Dict[str, float] = {}

    if batch["has_segmentation"]:
        if outputs.segmentation_logits is None:
            raise RuntimeError("segmentation labels are present but the model did not emit logits")
        logits = outputs.segmentation_logits
        target = batch["pixel_mask"]
        if target.shape[-2:] != logits.shape[-2:]:
            raise RuntimeError("segmentation spatial size mismatch")
        if batch.get("pixel_valid") is not None:
            value = _masked_bce_dice(logits, target, batch["pixel_valid"])
        else:
            value = seg_loss(logits, target[:, 0])
        total = total + weights.segmentation * value
        parts["segmentation"] = float(value.detach())
    else:
        parts["segmentation"] = 0.0

    if batch["has_scene"]:
        if outputs.scene_logits is None:
            raise RuntimeError("scene labels are present but no matching scene head ran")
        value = F.cross_entropy(outputs.scene_logits, batch["scene_index"].to(device))
        total = total + weights.scene * value
        parts["scene"] = float(value.detach())
    else:
        parts["scene"] = 0.0

    if batch["has_mil"]:
        logit = outputs.auxiliary_features.get("mil_logit")
        if logit is None:
            raise RuntimeError("bag labels are present but MIL did not run")
        value = mil_bce_loss(logit, batch["bag_label"].to(device))
        total = total + weights.mil * value
        parts["mil"] = float(value.detach())
    else:
        parts["mil"] = 0.0

    if batch["has_detection"]:
        if outputs.candidate_scores is None or outputs.candidate_boxes is None:
            raise RuntimeError("boxes are present but the detector did not run")
        hw = batch["original_hw"][0]
        value = box_detection_loss(
            outputs.candidate_scores,
            outputs.candidate_boxes,
            batch["boxes_xyxy"],
            (int(hw[0]), int(hw[1])),
        )
        total = total + weights.detection * value
        parts["detection"] = float(value.detach())
    else:
        parts["detection"] = 0.0

    parts["total"] = float(total.detach())
    parts["n_active"] = float(batch["has_segmentation"]) + float(batch["has_scene"]) + float(batch["has_mil"]) + float(batch["has_detection"])
    return total, parts
