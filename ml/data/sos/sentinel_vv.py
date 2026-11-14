"""
Sentinel-only SOS VV adapter — uint8 PNG, 1-channel, mask policy v0.8.0.

Does not read PALSAR paths. Does not modify mask files on disk.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MASK_POLICY_VERSION = "0.8.0"
RGB_MAX_DIFF_TOLERANCE = 1.0


def sos_roots() -> Tuple[Path, Path]:
    root = Path(os.environ.get("MARINEX_DATA_ROOT", Path.home() / "marinex_data"))
    base = root / "raw" / "deep_sar_sos" / "extracted"
    return base / "images" / "images", base / "masks" / "masks"


@dataclass(frozen=True)
class SosPair:
    sample_id: str
    split: str
    image_path: Path
    mask_path: Path


def load_sos_pairs(split: str, *, sensor: str = "sentinel") -> List[SosPair]:
    img_root, msk_root = sos_roots()
    idir, mdir = img_root / split, msk_root / split
    pairs: List[SosPair] = []
    if not idir.is_dir():
        return pairs
    for ip in sorted(idir.glob(f"{sensor}_*.png")):
        mp = mdir / ip.name
        if not mp.is_file():
            continue
        m = re.match(rf"{sensor}_(\d+)\.png", ip.name, re.I)
        if not m:
            continue
        pairs.append(SosPair(m.group(1), split, ip, mp))
    return pairs


def preprocess_mask_array(raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (binary_target float32 HxW, valid float32 HxW)."""
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    raw = raw.astype(np.uint8)
    target = (raw >= 200).astype(np.float32)
    valid = ((raw == 0) | (raw >= 200)).astype(np.float32)
    return target, valid


def preprocess_image_array(arr: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    Collapse RGB to single channel when channels match.

    Normalisation: divide by 255 -> [0, 1] float32 (NOT REAL_S1 sigma0 dB).
    """
    meta: dict = {"channels_in": arr.shape[-1] if arr.ndim == 3 else 1}
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    else:
        c0, c1, c2 = arr[:, :, 0].astype(np.float32), arr[:, :, 1], arr[:, :, 2]
        d01 = float(np.max(np.abs(c0 - c1)))
        d02 = float(np.max(np.abs(c0 - c2)))
        if d01 > RGB_MAX_DIFF_TOLERANCE or d02 > RGB_MAX_DIFF_TOLERANCE:
            raise ValueError(f"RGB channels differ (max Δ={max(d01,d02):.2f})")
        gray = c0
        meta["rgb_collapsed"] = True
    gray = gray / 255.0
    meta["normalisation"] = "divide_by_255"
    return gray, meta


class SosSentinelVvDataset(Dataset):
    def __init__(self, pairs: List[SosPair], *, seed: int = 42, augment: bool = False):
        self.pairs = pairs
        self.seed = seed
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        p = self.pairs[idx]
        im = np.array(Image.open(p.image_path))
        raw_m = np.array(Image.open(p.mask_path))
        gray, _ = preprocess_image_array(im)
        target, valid = preprocess_mask_array(raw_m)
        x = torch.from_numpy(gray).unsqueeze(0).float()
        y = torch.from_numpy(target).unsqueeze(0).float()
        v = torch.from_numpy(valid).unsqueeze(0).float()
        valid_frac = float(valid.mean())
        return {
            "image": x,
            "mask": y,
            "valid": v,
            "valid_fraction": valid_frac,
            "sample_id": p.sample_id,
            "split": p.split,
        }
