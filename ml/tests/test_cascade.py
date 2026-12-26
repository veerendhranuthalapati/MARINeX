import numpy as np
import torch

from ml.cascade.classifier import fit_oil_threshold, prepare_classifier_input
from ml.cascade.data import ALLOWED_SPLITS, iter_split
from ml.cascade.features import build_feature_stack, in_channels_for
from ml.cascade.gates import apply_gate
from ml.cascade.scene_score import connected_region_score, mean_score, top_percent_score


def test_db_difference_is_vh_minus_vv():
    img = np.zeros((16, 16, 2), dtype=np.float32)
    img[..., 0] = -20.0
    img[..., 1] = -12.0
    stacked = build_feature_stack(img, "vh_vv_diff")
    assert stacked.shape == (16, 16, 3)
    assert np.allclose(stacked[..., 2], -8.0)
    assert in_channels_for("vh_vv") == 2
    assert in_channels_for("vh_vv_std") == 4


def test_scene_scores_separate_sparse_and_dense_maps():
    empty = np.zeros((32, 32), dtype=np.float32)
    blob = empty.copy()
    blob[8:16, 8:16] = 0.9
    assert mean_score(blob) < top_percent_score(blob)
    assert connected_region_score(blob, threshold=0.5, min_area=10) > 0
    assert connected_region_score(empty) == 0.0
    assert mean_score(empty) == 0.0


def test_gates_preserve_or_clear_maps():
    pix = np.full((8, 8), 0.7, dtype=np.float32)
    oil = np.array([0.05, 0.90, 0.05])
    look = np.array([0.05, 0.10, 0.85])
    uncertain = np.array([0.40, 0.35, 0.25])
    assert apply_gate(pix, oil, "hard", oil_threshold=0.5).mean() == pix.mean()
    assert apply_gate(pix, look, "hard", oil_threshold=0.5).sum() == 0
    assert np.allclose(apply_gate(pix, oil, "soft"), pix * 0.90)
    assert apply_gate(pix, look, "uncertainty").sum() == 0
    assert apply_gate(pix, uncertain, "uncertainty").mean() == pix.mean()
    assert apply_gate(pix, look, "none").mean() == pix.mean()


def test_classifier_input_and_train_threshold():
    img = np.zeros((64, 64, 2), dtype=np.float32)
    img[..., 0] = -50
    img[..., 1] = 10
    x = prepare_classifier_input(img, "vh_vv")
    assert x.shape == (2, 256, 256)
    assert torch.all(x[0] == 0) and torch.all(x[1] == 1)
    labels = np.array([1, 1, 2, 2, 0])
    oil_p = np.array([0.9, 0.8, 0.1, 0.15, 0.05])
    fit = fit_oil_threshold(labels, oil_p)
    assert fit["lookalike_flag_rate"] <= 0.20
    assert fit["oil_recall"] == 1.0


def test_locked_splits_are_refused():
    assert ALLOWED_SPLITS == ("TRAIN", "VAL")
    try:
        next(iter_split("TEST"))
    except RuntimeError as exc:
        assert "locked" in str(exc)
    else:
        raise AssertionError("TEST split must be refused")
