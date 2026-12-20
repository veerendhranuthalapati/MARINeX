"""Late fusion of verified environmental context (rejects mock / future data)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class EnvironmentalRecord:
    source: str
    acquisition_time: str
    wind_speed_mps: Optional[float]
    wind_direction_deg: Optional[float]
    quality_flag: str
    is_measured: bool


class EnvironmentalEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))

    def forward(self, x: torch.Tensor, missing_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if missing_mask is not None:
            x = x * (1.0 - missing_mask.float())
        return self.net(x)


class LateFusionBlock(nn.Module):
    def __init__(self, sar_channels: int, env_dim: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(sar_channels + env_dim, out_channels, 1)

    def forward(self, sar_feat: torch.Tensor, env_vec: torch.Tensor) -> torch.Tensor:
        b, _, h, w = sar_feat.shape
        env_map = env_vec.view(b, -1, 1, 1).expand(b, -1, h, w)
        return self.proj(torch.cat([sar_feat, env_map], dim=1))


def validate_environmental_record(rec: EnvironmentalRecord) -> None:
    if not rec.is_measured:
        raise ValueError("mock environmental data cannot be used for fusion training")
    if rec.source.lower() == "mock":
        raise ValueError("mock source rejected")