"""Multiple-instance pooling for scene-level labels (bag of crops)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pool_crop_embeddings(
    embeddings: torch.Tensor,
    scene_ids: torch.Tensor,
    mode: str = "mean",
    attention: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate per-crop embeddings into one vector per scene in the batch.

    Args:
        embeddings: (N, D) L2-normalized or raw features
        scene_ids: (N,) integer scene bag ids (same id => same scene)
        mode: mean | max | attention
        attention: required when mode == attention

    Returns:
        pooled: (B, D) unique scenes in order of first appearance
        unique_ids: (B,) scene id per row
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be (N, D)")
    unique_ids = torch.unique(scene_ids, sorted=True)
    rows = []
    for sid in unique_ids:
        mask = scene_ids == sid
        bag = embeddings[mask]
        if mode == "mean":
            rows.append(bag.mean(dim=0))
        elif mode == "max":
            rows.append(bag.max(dim=0).values)
        elif mode == "attention":
            if attention is None:
                raise ValueError("attention module required for attention pooling")
            weights = attention(bag)
            weights = F.softmax(weights, dim=0)
            rows.append((bag * weights).sum(dim=0))
        else:
            raise ValueError("unknown pooling mode: %s" % mode)
    return torch.stack(rows, dim=0), unique_ids


class AttentionMILPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        """bag (K, D) -> weights (K, 1) unnormalized scores."""
        return self.score(bag)