"""Per-scene median normalization (v2 campaign, opt-in)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from ml.data.real.dataset import normalize_raster


def valid_mask(img: np.ndarray) -> np.ndarray:
    """Finite pixels (no explicit nodata sentinels in compact cache)."""
    if img.ndim == 2:
        return np.isfinite(img)
    return np.isfinite(img).all(axis=-1)


def scene_channel_medians(img: np.ndarray) -> Tuple[float, float]:
    m = valid_mask(img)
    if img.ndim == 2:
        ch = img[m]
        return float(np.median(ch)) if ch.size else 0.0, float(np.median(ch)) if ch.size else 0.0
    vv = img[:, :, 0][m]
    vh = img[:, :, 1][m]
    return (float(np.median(vv)) if vv.size else 0.0,
            float(np.median(vh)) if vh.size else 0.0)


def dark_fraction_vh(img: np.ndarray, thr_db: float = -22.0) -> float:
    if img.ndim < 3:
        return float("nan")
    vh = img[:, :, 1]
    m = valid_mask(img)
    n = int(m.sum())
    if n == 0:
        return 0.0
    return float((vh < thr_db)[m].sum() / n)


def apply_scene_norm_median(
    img: np.ndarray,
    vv_med: float,
    vh_med: float,
    global_vv: float,
    global_vh: float,
) -> np.ndarray:
    out = img.astype(np.float32, copy=True)
    if out.ndim == 2:
        out = out - vv_med + global_vv
    else:
        out[:, :, 0] = out[:, :, 0] - vv_med + global_vv
        out[:, :, 1] = out[:, :, 1] - vh_med + global_vh
    return normalize_raster(out)


def compute_global_train_medians(
    rows: Iterable,
    load_pair_fn,
) -> Tuple[float, float]:
    vv_meds, vh_meds = [], []
    for r in rows:
        pair = load_pair_fn(r)
        if pair is None:
            continue
        img, _ = pair
        vv, vh = scene_channel_medians(img)
        vv_meds.append(vv)
        vh_meds.append(vh)
    return float(np.median(vv_meds)), float(np.median(vh_meds))


def write_sidecar(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "vv_median", "vh_median", "dark_frac_vh_m22", "valid_fraction"]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_sidecar(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {r["sample_id"]: r for r in csv.DictReader(fh)}