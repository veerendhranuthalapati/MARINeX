"""Three-class REAL_S1 scene classifier helpers."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.cascade.features import build_feature_stack
from ml.models.classifier import OilLookalikeClassifier


def prepare_classifier_input(img: np.ndarray, mode: str = "vh_vv") -> torch.Tensor:
    feat = build_feature_stack(img, mode)
    x = torch.from_numpy(np.ascontiguousarray(feat)).permute(2, 0, 1)[None].float()
    scaled = []
    for i in range(x.shape[1]):
        ch = x[:, i : i + 1]
        if i < 2:
            scaled.append((ch.clamp(-50, 10) + 50) / 60)
        elif mode == "vh_vv_diff":
            scaled.append((ch.clamp(-30, 30) + 30) / 60)
        else:
            scaled.append(ch.clamp(0, 20) / 20)
    x = torch.cat(scaled, dim=1)
    return F.interpolate(x, size=(256, 256), mode="area")[0]


def build_classifier(mode: str = "vh_vv") -> OilLookalikeClassifier:
    from ml.cascade.features import in_channels_for

    return OilLookalikeClassifier(in_channels=in_channels_for(mode), num_classes=3)


def fit_oil_threshold(labels: np.ndarray, oil_proba: np.ndarray, max_lookalike_flag: float = 0.20) -> dict:
    """Fit on TRAIN predictions only. labels use classifier ids: 0 clean, 1 oil, 2 look-alike."""
    labels = np.asarray(labels)
    oil_proba = np.asarray(oil_proba, dtype=np.float64)
    look = labels == 2
    oil = labels == 1
    candidates = np.unique(np.concatenate([[0.0], oil_proba, [1.0]]))
    chosen = None
    for thr in candidates:
        flag = float((oil_proba[look] >= thr).mean()) if look.any() else 0.0
        rec = float((oil_proba[oil] >= thr).mean()) if oil.any() else 0.0
        if flag <= max_lookalike_flag:
            chosen = {"threshold": float(thr), "lookalike_flag_rate": flag, "oil_recall": rec, "rule": "lowest_threshold_lookalike_flag_le_0.20"}
            break
    if chosen is None:
        best = None
        for thr in candidates:
            flag = float((oil_proba[look] >= thr).mean()) if look.any() else 0.0
            rec = float((oil_proba[oil] >= thr).mean()) if oil.any() else 0.0
            score = rec - flag
            if best is None or score > best["score"]:
                best = {
                    "threshold": float(thr),
                    "lookalike_flag_rate": flag,
                    "oil_recall": rec,
                    "score": score,
                    "rule": "max_oil_recall_minus_lookalike_flag",
                }
        chosen = best
    return chosen
