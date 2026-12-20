"""
RoLA-inspired SAR embedding direction diagnostics (adaptation only — not CLIP).

TRAIN-only centroids; no TEST threshold tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


SCENE_CLASS_NAMES = ("OIL", "LOOKALIKE", "CLEAN_SEA")


@dataclass
class RepresentationDirectionReport:
    centroids: Dict[str, np.ndarray]
    directions: Dict[str, np.ndarray]
    cosine_scores: Optional[np.ndarray] = None
    linear_probe_accuracy: Optional[float] = None
    silhouette: Optional[float] = None


def class_centroids(embeddings: np.ndarray, labels: np.ndarray, class_ids: Tuple[int, ...] = (0, 1, 2)) -> Dict[str, np.ndarray]:
    out = {}
    for cid in class_ids:
        mask = labels == cid
        if mask.sum() == 0:
            continue
        out[SCENE_CLASS_NAMES[cid] if cid < len(SCENE_CLASS_NAMES) else str(cid)] = embeddings[mask].mean(axis=0)
    return out


def mean_difference_direction(mu_a: np.ndarray, mu_b: np.ndarray) -> np.ndarray:
    d = mu_b - mu_a
    norm = np.linalg.norm(d) + 1e-12
    return d / norm


def cosine_to_direction(embeddings: np.ndarray, direction: np.ndarray) -> np.ndarray:
    e = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    d = direction / (np.linalg.norm(direction) + 1e-12)
    return e @ d


def fit_linear_probe_train_only(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    from numpy.linalg import lstsq

    ones = np.ones((x_train.shape[0], 1), dtype=x_train.dtype)
    w, _, _, _ = lstsq(np.concatenate([x_train, ones], axis=1), y_train.astype(np.float64), rcond=None)
    ones_e = np.ones((x_eval.shape[0], 1), dtype=x_eval.dtype)
    pred = np.round(np.concatenate([x_eval, ones_e], axis=1) @ w).astype(int)
    return float((pred == y_eval).mean())


def silhouette_score_simple(embeddings: np.ndarray, labels: np.ndarray) -> float:
    try:
        from sklearn.metrics import silhouette_score

        if len(np.unique(labels)) < 2:
            return float("nan")
        return float(silhouette_score(embeddings, labels))
    except ImportError:
        return float("nan")


def analyze_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    split_name: str = "TRAIN",
) -> RepresentationDirectionReport:
    if split_name.upper() != "TRAIN":
        raise ValueError("centroids/directions must be fit on TRAIN only (got %s)" % split_name)
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    cents = class_centroids(embeddings, labels)
    directions = {}
    if "OIL" in cents and "LOOKALIKE" in cents:
        directions["lookalike_minus_oil"] = mean_difference_direction(cents["OIL"], cents["LOOKALIKE"])
    if "OIL" in cents and "CLEAN_SEA" in cents:
        directions["clean_minus_oil"] = mean_difference_direction(cents["OIL"], cents["CLEAN_SEA"])
    if "LOOKALIKE" in cents and "CLEAN_SEA" in cents:
        directions["clean_minus_lookalike"] = mean_difference_direction(cents["LOOKALIKE"], cents["CLEAN_SEA"])
    cos = None
    if "lookalike_minus_oil" in directions:
        cos = cosine_to_direction(embeddings, directions["lookalike_minus_oil"])
    sil = silhouette_score_simple(embeddings, labels)
    return RepresentationDirectionReport(
        centroids=cents,
        directions=directions,
        cosine_scores=cos,
        silhouette=sil,
    )