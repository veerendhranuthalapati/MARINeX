"""Equivalence: metrics_at_threshold vs metrics_at_threshold_cached."""
import numpy as np
import pytest

from ml.evaluation.retrain_eval_core import (
    gt_component_label_ids,
    metrics_at_threshold,
    metrics_at_threshold_cached,
    reference_gate_a2,
)


def _cached_tuple(probs, gt, thr):
    gt_pos = gt > 0
    gt_n, gt_labels, gt_ids = gt_component_label_ids((gt > 0).astype(np.uint8))
    c = metrics_at_threshold_cached(probs, gt_pos, gt_labels, gt_ids, gt_n, thr)
    d = metrics_at_threshold(probs, gt, thr)
    keys = (
        "pred_pixels", "tp_pixels", "pred_blobs_ge10",
        "zero_overlap_blobs", "gt_components_ge10", "gt_components_hit",
    )
    return c, d, keys


def assert_equiv(probs, gt, thr):
    c, d, keys = _cached_tuple(probs, gt, thr)
    for k in keys:
        assert c[k] == d[k], "%s thr=%s c=%s d=%s" % (k, thr, c[k], d[k])


def test_low_threshold_disconnected_fp_regions():
    """Review fixture: 0.03 blob outside 0.05 ROI must count at thr=0.02."""
    probs = np.zeros((16, 16), dtype=np.float32)
    probs[0:3, 0:4] = 0.9
    probs[12:15, 12:16] = 0.03
    gt = np.zeros((16, 16), dtype=np.uint8)
    assert_equiv(probs, gt, 0.02)


def test_all_positive_small_image_zero_blobs():
    probs = np.full((3, 3), 0.99, dtype=np.float32)
    gt = np.zeros((3, 3), dtype=np.uint8)
    assert_equiv(probs, gt, 0.5)


def test_empty_both():
    probs = np.zeros((8, 8), dtype=np.float32)
    gt = np.zeros((8, 8), dtype=np.uint8)
    for thr in (0.02, 0.5, 0.91):
        assert_equiv(probs, gt, thr)


def test_partial_overlap():
    gt = np.zeros((12, 12), dtype=np.uint8)
    gt[4:8, 4:8] = 1
    probs = np.zeros((12, 12), dtype=np.float32)
    probs[4:8, 4:8] = 0.95
    probs[0, 0:10] = 0.04
    for thr in (0.03, 0.5, 0.91):
        assert_equiv(probs, gt, thr)


def test_reference_gate_rejects_wrong_threshold():
    m = {
        "protocol_version": "retrain_eval_reviewed_v3_2026-12-02",
        "report_threshold": 0.5,
        "n_val_scenes": 386,
        "M1": {"global_at_report_thr": {"dice": 0.2054, "iou": 0.1145}},
    }
    g = reference_gate_a2(m)
    assert g["passed"] is False
    assert g["checks"]["threshold"] is False