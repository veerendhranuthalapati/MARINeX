"""Scene aggregation scores for a reconstructed 2048x2048 probability map."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

SCENE_SCORES = ("mean", "top1pct", "connected")


def _as_prob(prob: np.ndarray) -> np.ndarray:
    p = np.asarray(prob, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("scene score expects a 2-D probability map")
    if not np.isfinite(p).all():
        raise ValueError("nonfinite probability map")
    return p


def mean_score(prob: np.ndarray) -> float:
    return float(_as_prob(prob).mean())


def top_percent_score(prob: np.ndarray, fraction: float = 0.01) -> float:
    p = _as_prob(prob).ravel()
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    k = max(1, int(round(fraction * p.size)))
    top = np.partition(p, p.size - k)[-k:]
    return float(top.mean())


def connected_region_score(
    prob: np.ndarray,
    threshold: float = 0.5,
    min_area: int = 100,
) -> float:
    """Largest connected predicted region, as a fraction of scene pixels."""
    p = _as_prob(prob)
    mask = p >= float(threshold)
    labels, n_lab = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n_lab == 0:
        return 0.0
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    areas[areas < int(min_area)] = 0
    return float(areas.max() / p.size)


def scene_score(prob: np.ndarray, name: str = "mean") -> float:
    if name == "mean":
        return mean_score(prob)
    if name == "top1pct":
        return top_percent_score(prob)
    if name == "connected":
        return connected_region_score(prob)
    raise ValueError(f"unknown scene score {name!r}; expected {SCENE_SCORES}")
