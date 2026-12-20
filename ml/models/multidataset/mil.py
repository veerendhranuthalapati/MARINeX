"""Attention MIL. Instance scores are not ground-truth pixel masks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionMIL(nn.Module):
    """Each spatial cell of a feature map is one instance. Softmax is over instances."""

    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1)
        self.classifier = nn.Linear(channels, 1)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if feat.ndim != 4:
            raise ValueError("MIL features must be NCHW")
        n, channels, _, _ = feat.shape
        scores = self.score(feat).view(n, -1)
        weights = torch.softmax(scores, dim=1)
        instances = feat.reshape(n, channels, -1)
        bag = torch.bmm(instances, weights.unsqueeze(-1)).squeeze(-1)
        logit = self.classifier(bag)
        return logit, weights


def topk_pool(weights: torch.Tensor, k: int) -> torch.Tensor:
    """Renormalized top-k attention. ``weights`` is (N, K) and already sums to 1."""
    if k < 1:
        raise ValueError("k must be positive")
    k = min(k, weights.shape[1])
    vals, idx = torch.topk(weights, k=k, dim=1)
    keep = torch.zeros_like(weights)
    keep.scatter_(1, idx, vals)
    return keep / keep.sum(dim=1, keepdim=True).clamp_min(1e-8)


def mil_bce_loss(logit: torch.Tensor, bag_label: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logit.view(-1), bag_label.float().view(-1))
