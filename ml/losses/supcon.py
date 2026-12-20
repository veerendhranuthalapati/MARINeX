"""
Supervised contrastive loss (L2-normalized embeddings).

Adaptation of Khosla et al. supcon; not tied to a specific SAR paper implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    mask_invalid: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Args:
        features: (N, D) L2-normalized
        labels: (N,) integer class labels
        temperature: scalar > 0
        mask_invalid: (N,) True = drop sample
    """
    if features.numel() == 0:
        return features.new_zeros(())
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    device = features.device
    n = features.shape[0]
    if n < 2:
        return features.new_zeros(())

    labels = labels.view(-1)
    if mask_invalid is not None:
        keep = ~mask_invalid.view(-1).bool()
        features = features[keep]
        labels = labels[keep]
        n = features.shape[0]
        if n < 2:
            return features.new_zeros(())

    features = F.normalize(features.float(), p=2, dim=1)
    sim = torch.matmul(features, features.T) / temperature
    logits_mask = torch.ones_like(sim, device=device) - torch.eye(n, device=device)
    sim = sim * logits_mask + (1.0 - logits_mask) * (-1e9)

    labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = labels_eq.float() * logits_mask
    pos_count = pos_mask.sum(dim=1)
    valid_anchor = pos_count > 0
    if not valid_anchor.any():
        return features.new_zeros(())

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / pos_count.clamp(min=1.0)
    loss = -mean_log_prob_pos[valid_anchor].mean()
    if torch.isnan(loss) or torch.isinf(loss):
        return features.new_zeros(())
    return loss


class SupervisedContrastiveLoss(nn.Module):
    supervision: str = "scene_class_embeddings"

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        mask_invalid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return supervised_contrastive_loss(features, labels, self.temperature, mask_invalid)