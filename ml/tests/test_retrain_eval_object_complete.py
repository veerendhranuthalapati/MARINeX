"""Object metric completion at data-dependent thresholds (e.g. oil recall @ 0.94)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.evaluation.retrain_eval_core import (
    OBJECT_SEARCH_GRID,
    aggregate_metrics,
    apply_object_metrics_to_record,
    audit_object_metric_coverage,
    object_thresholds_required,
    scene_record,
    threshold_at_oil_pixel_recall,
)


def _make_oil_record(probs, mask, sid="oil1"):
    return scene_record(
        sample_id=sid,
        parent_scene_id="p",
        klass="oil",
        split="VAL",
        image_shape=mask.shape,
        total_pixels=int(mask.size),
        scene_seconds=0.0,
        probs=probs,
        mask=mask,
        object_thr_grid=OBJECT_SEARCH_GRID,
    )


def test_aggregate_refuses_missing_object_at_oil50_point():
    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[8:20, 8:20] = 1
    probs = np.zeros((32, 32), dtype=np.float32)
    probs[8:20, 8:20] = 0.94
    rec = _make_oil_record(probs, gt)
    oil50 = threshold_at_oil_pixel_recall([rec], 0.50)
    assert oil50.get("reachable")
    assert float(oil50["threshold"]) == pytest.approx(0.94)
    with pytest.raises(ValueError, match="object metrics not computed"):
        aggregate_metrics([rec], 0.92)


def test_patch_then_aggregate_succeeds():
    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[8:20, 8:20] = 1
    probs = np.zeros((32, 32), dtype=np.float32)
    probs[8:20, 8:20] = 0.94
    rec = _make_oil_record(probs, gt)
    oil50 = threshold_at_oil_pixel_recall([rec], 0.50)
    required = object_thresholds_required(0.92, oil50)
    cov = audit_object_metric_coverage([rec], required)
    assert cov
    _, need = cov[0]
    rec2 = apply_object_metrics_to_record(rec, probs, gt, need)
    assert not audit_object_metric_coverage([rec2], required)
    m = aggregate_metrics([rec2], 0.92)
    assert m["oil_pixel_recall_50"]["threshold"] == pytest.approx(0.94)