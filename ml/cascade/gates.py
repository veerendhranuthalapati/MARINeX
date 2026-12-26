"""Hard, soft, and uncertainty gates for classifier + segmenter cascade."""
from __future__ import annotations

import numpy as np

# Labels match scripts/real_s1_scene_classifier.py: 0 clean, 1 oil, 2 look-alike.
CLEAN, OIL, LOOKALIKE = 0, 1, 2
GATES = ("none", "hard", "soft", "uncertainty")


def _probs(pixel_prob: np.ndarray, scene_proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pix = np.asarray(pixel_prob, dtype=np.float32)
    scene = np.asarray(scene_proba, dtype=np.float64).reshape(-1)
    if pix.ndim != 2:
        raise ValueError("pixel map must be 2-D")
    if scene.shape != (3,):
        raise ValueError("scene probabilities must have shape (3,)")
    if not np.isfinite(pix).all() or not np.isfinite(scene).all():
        raise ValueError("nonfinite cascade inputs")
    return pix, scene


def hard_gate(pixel_prob: np.ndarray, scene_proba: np.ndarray, oil_threshold: float) -> np.ndarray:
    pix, scene = _probs(pixel_prob, scene_proba)
    if scene[OIL] < float(oil_threshold):
        return np.zeros_like(pix)
    return pix


def soft_gate(pixel_prob: np.ndarray, scene_proba: np.ndarray) -> np.ndarray:
    pix, scene = _probs(pixel_prob, scene_proba)
    return (pix * np.float32(scene[OIL])).astype(np.float32, copy=False)


def uncertainty_gate(
    pixel_prob: np.ndarray,
    scene_proba: np.ndarray,
    reject_confidence: float = 0.80,
    oil_ceiling: float = 0.20,
) -> np.ndarray:
    """Reject only high-confidence negatives; send uncertain scenes through."""
    pix, scene = _probs(pixel_prob, scene_proba)
    negative = max(float(scene[CLEAN]), float(scene[LOOKALIKE]))
    if negative >= float(reject_confidence) and float(scene[OIL]) < float(oil_ceiling):
        return np.zeros_like(pix)
    return pix


def apply_gate(
    pixel_prob: np.ndarray,
    scene_proba: np.ndarray,
    name: str,
    *,
    oil_threshold: float = 0.5,
    reject_confidence: float = 0.80,
    oil_ceiling: float = 0.20,
) -> np.ndarray:
    if name == "none":
        pix, _ = _probs(pixel_prob, scene_proba)
        return pix
    if name == "hard":
        return hard_gate(pixel_prob, scene_proba, oil_threshold)
    if name == "soft":
        return soft_gate(pixel_prob, scene_proba)
    if name == "uncertainty":
        return uncertainty_gate(pixel_prob, scene_proba, reject_confidence, oil_ceiling)
    raise ValueError(f"unknown gate {name!r}; expected {GATES}")
