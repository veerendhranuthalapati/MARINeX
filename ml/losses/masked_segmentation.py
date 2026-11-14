"""Masked BCE + Dice for ambiguous-pixel ignore regions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    loss = loss * valid
    denom = valid.sum().clamp_min(1.0)
    return loss.sum() / denom


def masked_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    inter = (prob * target * valid).sum()
    union = ((prob + target) * valid).sum()
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice


def masked_bce_dice(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    dice_weight: float = 0.5,
) -> torch.Tensor:
    bce = masked_bce_with_logits(logits, target, valid)
    dice = masked_dice_loss(logits, target, valid)
    return bce + dice_weight * dice
