"""
Optional foundation segmentation adapter (OSDA-SAM-inspired; not full SAM by default).

Memory: diagnostic smoke only on 6 GB GPUs unless user supplies checkpoint + study.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InputDomainAdaptationBlock(nn.Module):
    """Lightweight residual adapter before a frozen backbone."""

    def __init__(self, in_channels: int, out_channels: int | None = None):
        super().__init__()
        oc = out_channels or in_channels
        self.norm = nn.InstanceNorm2d(in_channels, affine=True)
        self.conv = nn.Conv2d(in_channels, oc, 3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.res = nn.Conv2d(oc, oc, 1) if oc == in_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.conv(self.norm(x)))
        if self.res is not None:
            return x + self.res(y)
        return y


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.alpha = alpha
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * (self.alpha / max(self.rank, 1))


class ResidualFeatureAdapter(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


def estimate_sam_vram_mib(image_size: int, batch: int = 1) -> float:
    """Conservative placeholder — NOT YET MEASURED on host GPU."""
    pixels = image_size * image_size * batch
    return pixels * 4.0 / (2 ** 20) * 12.0