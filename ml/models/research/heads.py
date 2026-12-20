"""Optional research heads (segmentation-agnostic dimensions)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.research.mil_pooling import AttentionMILPooling


class ContrastiveProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        z = self.net(x)
        return F.normalize(z, p=2, dim=1)


class SceneClassificationHead(nn.Module):
    SCENE_CLASSES = ("OIL", "LOOKALIKE", "CLEAN_SEA")

    def __init__(self, in_dim: int, num_classes: int = 3, dropout: float = 0.1, pooling: str = "mean"):
        super().__init__()
        self.pooling = pooling
        self._attn_pool = AttentionMILPooling(in_dim) if pooling == "attention" else None
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_dim, num_classes),
        )

    def forward_features(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim == 4:
            return F.adaptive_avg_pool2d(feat, 1).flatten(1)
        return feat

    def forward(self, feat: torch.Tensor, scene_ids: torch.Tensor | None = None) -> torch.Tensor:
        if scene_ids is not None and feat.ndim == 2:
            from ml.models.research.mil_pooling import pool_crop_embeddings

            pooled, _ = pool_crop_embeddings(
                feat,
                scene_ids,
                mode=self.pooling,
                attention=self._attn_pool,
            )
            return self.classifier(pooled)
        vec = self.forward_features(feat)
        return self.classifier(vec)


class BoundaryHead(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.conv(feat)


class LightweightCandidateHead(nn.Module):
    """Anchor-free coarse candidates from a mid-level feature map (research stub)."""

    def __init__(self, in_channels: int, num_classes: int = 4):
        super().__init__()
        self.cls = nn.Conv2d(in_channels, num_classes, 1)
        self.obj = nn.Conv2d(in_channels, 1, 1)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cls(feat), torch.sigmoid(self.obj(feat))