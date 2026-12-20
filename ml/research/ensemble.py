"""Ensemble complementarity metrics and probability fusion (VAL-fit weights prohibited as unbiased TEST)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def probability_average(probs: List[np.ndarray], weights: List[float] | None = None) -> np.ndarray:
    stack = np.stack(probs, axis=0).astype(np.float64)
    if weights is None:
        return stack.mean(axis=0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return (stack * w[:, None, None]).sum(axis=0)


def logit_average(logits: List[np.ndarray]) -> np.ndarray:
    import scipy.special

    probs = [scipy.special.expit(x) for x in logits]
    p = probability_average(probs)
    return np.log(p / (1.0 - p + 1e-12))


def complementarity_report(prob_a: np.ndarray, prob_b: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    pred_a = prob_a >= 0.5
    pred_b = prob_b >= 0.5
    y = y_true > 0
    fn_a = y & ~pred_a
    rescued = fn_a & pred_b
    fp_b = ~y & pred_b
    return {
        "pixel_corr": float(np.corrcoef(prob_a.ravel(), prob_b.ravel())[0, 1]),
        "shared_fp_rate": float((~y & pred_a & pred_b).mean()),
        "fn_rescued_by_b": float(rescued.sum() / max(fn_a.sum(), 1)),
        "extra_fp_from_b": float(fp_b.sum() / max((~y).sum(), 1)),
    }