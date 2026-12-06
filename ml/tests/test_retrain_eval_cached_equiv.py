"""Equivalence: metrics_at_threshold vs metrics_at_threshold_cached."""
import numpy as np
import pytest

import time

from ml.evaluation.retrain_eval_core import (
    OBJECT_COMPONENT_COUNTING_VERSION,
    gt_component_label_ids,
    metrics_at_threshold,
    metrics_at_threshold_cached,
    metrics_at_threshold_cached_reference,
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
    gt_pos = gt > 0
    gt_n, gt_labels, gt_ids = gt_component_label_ids((gt > 0).astype(np.uint8))
    ref = metrics_at_threshold_cached_reference(probs, gt_pos, gt_labels, gt_ids, gt_n, thr)
    for k in keys:
        assert c[k] == ref[k], "ref %s thr=%s" % (k, thr)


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


def test_fragmented_many_components():
    rng = np.random.default_rng(7)
    gt = np.zeros((48, 48), dtype=np.uint8)
    for y in range(4, 44, 10):
        for x in range(4, 44, 11):
            gt[y : y + 6, x : x + 5] = 1
    probs = rng.random((48, 48)).astype(np.float32) * 0.3
    probs[gt > 0] = 0.85
    for thr in (0.2, 0.5, 0.91):
        assert_equiv(probs, gt, thr)


def test_diagonal_and_border_touch():
    gt = np.zeros((20, 20), dtype=np.uint8)
    for i in range(2, 18):
        gt[i, i] = 1
        gt[0, i] = 1
    probs = np.zeros((20, 20), dtype=np.float32)
    probs[gt > 0] = 0.8
    probs[3:6, 3:6] = 0.4
    assert_equiv(probs, gt, 0.5)


def test_component_counting_version_exposed():
    assert OBJECT_COMPONENT_COUNTING_VERSION.startswith("v2_")


def test_cached_faster_than_reference_on_fragmented_fixture():
    rng = np.random.default_rng(99)
    gt = np.zeros((128, 128), dtype=np.uint8)
    for _ in range(30):
        y, x = int(rng.integers(4, 110)), int(rng.integers(4, 110))
        gt[y : y + 8, x : x + 7] = 1
    probs = (rng.random((128, 128)) * 0.25).astype(np.float32)
    probs[gt > 0] = 0.75
    thr = 0.5
    gt_pos = gt > 0
    gt_n, gt_labels, gt_ids = gt_component_label_ids((gt > 0).astype(np.uint8))
    t0 = time.perf_counter()
    for _ in range(30):
        metrics_at_threshold_cached_reference(probs, gt_pos, gt_labels, gt_ids, gt_n, thr)
    ref_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _ in range(30):
        metrics_at_threshold_cached(probs, gt_pos, gt_labels, gt_ids, gt_n, thr)
    fast_s = time.perf_counter() - t1
    assert fast_s < ref_s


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