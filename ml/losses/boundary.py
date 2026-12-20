"""Boundary-aware losses derived only from authentic oil masks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryBCELoss(nn.Module):
    supervision: str = "oil_mask_boundaries"

    def forward(self, logits: torch.Tensor, boundary_targets: torch.Tensor) -> torch.Tensor:
        if boundary_targets.sum() == 0:
            return logits.new_zeros(())
        return F.binary_cross_entropy_with_logits(logits.squeeze(1), boundary_targets.squeeze(1).float())


class BoundaryDiceLoss(nn.Module):
    supervision: str = "oil_mask_boundaries"

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, boundary_targets: torch.Tensor) -> torch.Tensor:
        if boundary_targets.sum() == 0:
            return logits.new_zeros(())
        probs = torch.sigmoid(logits.squeeze(1))
        t = boundary_targets.squeeze(1).float()
        inter = (probs * t).sum(dim=(1, 2))
        den = probs.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
        dice = (2 * inter + self.eps) / (den + self.eps)
        return (1.0 - dice).mean()


class DistanceWeightedMaskLoss(nn.Module):
    """Weights segmentation BCE by signed distance transform (oil masks only)."""

    supervision: str = "oil_mask_distance_transform"

    def forward(self, logits: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits.squeeze(1), mask.squeeze(1).float(), reduction="none")
        w = weight.squeeze(1).float()
        w = w / w.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        return (bce * w).sum(dim=(1, 2)).mean()