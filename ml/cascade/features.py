"""Dual-pol scene features for REAL_S1 Sigma0 dB inputs.

Cache order is VH then VV. Inputs are already decibels, so the linear
backscatter log-ratio is ``VH_dB - VV_dB``. Dividing the two dB channels is
not that ratio.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

FEATURE_MODES = ("vh_vv", "vh_vv_diff", "vh_vv_std", "vh_vv_contrast")
WINDOW = 9


def _as_hwc(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != 2:
        raise ValueError("expected HxWx2 VH/VV Sigma0 dB image")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite image")
    return np.clip(x, -50.0, 10.0)


def _local_moments(channel: np.ndarray, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    t = torch.from_numpy(np.ascontiguousarray(channel))[None, None]
    pad = window // 2
    mean = F.avg_pool2d(t, kernel_size=window, stride=1, padding=pad)
    mean_sq = F.avg_pool2d(t * t, kernel_size=window, stride=1, padding=pad)
    var = (mean_sq - mean * mean).clamp_min(0.0)
    return mean[0, 0].numpy(), torch.sqrt(var)[0, 0].numpy()


def build_feature_stack(img: np.ndarray, mode: str = "vh_vv") -> np.ndarray:
    """Return HxWxC float32 features for one clipped scene."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"unknown feature mode {mode!r}; expected {FEATURE_MODES}")
    x = _as_hwc(img)
    vh, vv = x[..., 0], x[..., 1]
    channels = [vh, vv]
    if mode == "vh_vv_diff":
        channels.append(vh - vv)
    elif mode == "vh_vv_std":
        channels.append(_local_moments(vh)[1])
        channels.append(_local_moments(vv)[1])
    elif mode == "vh_vv_contrast":
        vh_mean, _ = _local_moments(vh)
        vv_mean, _ = _local_moments(vv)
        channels.append(vh_mean - vh)
        channels.append(vv_mean - vv)
    return np.stack(channels, axis=-1).astype(np.float32, copy=False)


def in_channels_for(mode: str) -> int:
    return int(build_feature_stack(np.zeros((16, 16, 2), dtype=np.float32), mode).shape[-1])
