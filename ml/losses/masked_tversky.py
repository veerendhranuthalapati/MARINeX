"""Masked BCE + Tversky for recall-oriented Cantarell fine-tuning."""

from __future__ import annotations

import torch

from ml.losses.masked_segmentation import masked_bce_with_logits


def masked_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    alpha: float = 0.3,
    beta: float = 0.7,
    eps: float = 1e-6,
) -> torch.Tensor:
    """alpha weights FP, beta weights FN (beta > alpha → recall emphasis)."""
    prob = torch.sigmoid(logits)
    tp = (prob * target * valid).sum()
    fp = (prob * (1.0 - target) * valid).sum()
    fn = ((1.0 - prob) * target * valid).sum()
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return 1.0 - tversky


def masked_bce_tversky(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    alpha: float = 0.3,
    beta: float = 0.7,
    tversky_weight: float = 0.5,
) -> torch.Tensor:
    bce = masked_bce_with_logits(logits, target, valid)
    tv = masked_tversky_loss(logits, target, valid, alpha=alpha, beta=beta)
    return bce + tversky_weight * tv
