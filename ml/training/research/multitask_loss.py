"""Composable research losses with explicit supervision declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from ml.losses.supcon import SupervisedContrastiveLoss
from ml.models.research.output_contract import ModelOutputContract


@dataclass
class MultiTaskLossWeights:
    segmentation: float = 1.0
    contrastive: float = 0.0
    scene: float = 0.0
    boundary: float = 0.0


class ResearchMultiTaskLoss(nn.Module):
    def __init__(self, seg_loss: nn.Module, weights: MultiTaskLossWeights | None = None, temperature: float = 0.07):
        super().__init__()
        self.seg_loss = seg_loss
        self.weights = weights or MultiTaskLossWeights()
        self.supcon = SupervisedContrastiveLoss(temperature=temperature)
        self.scene_ce = nn.CrossEntropyLoss()

    def forward(
        self,
        outputs: ModelOutputContract,
        seg_targets: torch.Tensor,
        scene_labels: Optional[torch.Tensor] = None,
        boundary_targets: Optional[torch.Tensor] = None,
        contrastive_labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        logits = outputs.segmentation_logits_or_raise()
        parts: dict = {}
        n_seg = int(seg_targets.numel() > 0)
        l_seg = self.seg_loss(logits, seg_targets) if n_seg else logits.sum() * 0.0
        total = self.weights.segmentation * l_seg
        parts["L_seg"] = float(l_seg.detach())
        parts["seg_active"] = n_seg > 0
        parts["seg_n"] = n_seg

        n_con = int(
            self.weights.contrastive > 0
            and outputs.contrastive_embedding is not None
            and contrastive_labels is not None
            and contrastive_labels.numel() > 0
        )
        if n_con:
            lc = self.supcon(outputs.contrastive_embedding, contrastive_labels)
            if torch.isfinite(lc):
                total = total + self.weights.contrastive * lc
                parts["L_contrastive"] = float(lc.detach())
            else:
                parts["L_contrastive"] = float("nan")
        else:
            parts["L_contrastive"] = 0.0
        parts["contrastive_active"] = bool(n_con)
        parts["contrastive_n"] = int(contrastive_labels.numel()) if contrastive_labels is not None else 0

        n_scene = int(
            self.weights.scene > 0
            and outputs.scene_logits is not None
            and scene_labels is not None
            and scene_labels.numel() > 0
        )
        if n_scene:
            ls = self.scene_ce(outputs.scene_logits, scene_labels.long())
            total = total + self.weights.scene * ls
            parts["L_scene"] = float(ls.detach())
        else:
            parts["L_scene"] = 0.0
        parts["scene_active"] = bool(n_scene)
        parts["scene_n"] = int(scene_labels.numel()) if scene_labels is not None else 0

        n_bnd = int(
            self.weights.boundary > 0
            and outputs.boundary_logits is not None
            and boundary_targets is not None
            and boundary_targets.numel() > 0
        )
        if n_bnd:
            from ml.losses.boundary import BoundaryBCELoss

            lb = BoundaryBCELoss()(outputs.boundary_logits, boundary_targets)
            total = total + self.weights.boundary * lb
            parts["L_boundary"] = float(lb.detach())
        else:
            parts["L_boundary"] = 0.0
        parts["boundary_active"] = bool(n_bnd)

        if not torch.isfinite(total):
            raise FloatingPointError("non-finite multitask loss: %s" % parts)
        parts["L_total"] = float(total.detach())
        return total, parts