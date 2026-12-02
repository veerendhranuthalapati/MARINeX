"""Numerical and resume tests for retrain eval core."""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from ml.evaluation.retrain_eval_core import (
    EVAL_PROTOCOL_VERSION,
    OBJECT_SEARCH_GRID,
    aggregate_metrics,
    extract_blobs,
    load_jsonl_records,
    m3_false_alarms,
    m6_oil_recall,
    metrics_at_threshold,
    pooled_pixel_dice_iou,
    reference_gate_a2,
    repair_jsonl_to_last_valid,
    scene_record,
    thr_id,
)


def test_connected_components_nine_ten_eleven_pixels():
    mask = np.zeros((4, 24), dtype=np.uint8)
    mask[0, :9] = 1
    assert len(extract_blobs(mask)) == 0
    mask[0, :10] = 1
    assert len(extract_blobs(mask)) == 1
    mask[2, 12:23] = 1
    assert len(extract_blobs(mask)) == 2


def test_perfect_overlap_dice_one():
    gt = np.zeros((4, 4), dtype=np.uint8)
    gt[1:3, 1:3] = 1
    probs = np.zeros((4, 4), dtype=np.float32)
    probs[1:3, 1:3] = 0.9
    rec = scene_record(
        sample_id="t1", parent_scene_id="p", klass="oil", split="VAL",
        image_shape=gt.shape, total_pixels=16, scene_seconds=0.01,
        probs=probs, mask=gt, thr_grid=(0.5,), object_thr_grid=(0.5,),
    )
    d, i = pooled_pixel_dice_iou([rec], 0.5)
    assert abs(d - 1.0) < 1e-6
    assert abs(i - 1.0) < 1e-6


def test_empty_gt_false_positive_dice_zero():
    gt = np.zeros((4, 4), dtype=np.uint8)
    probs = np.full((4, 4), 0.9, dtype=np.float32)
    rec = scene_record(
        sample_id="t2", parent_scene_id="p", klass="oil", split="VAL",
        image_shape=gt.shape, total_pixels=16, scene_seconds=0.01,
        probs=probs, mask=gt, thr_grid=(0.5,), object_thr_grid=(0.5,),
    )
    d, i = pooled_pixel_dice_iou([rec], 0.5)
    assert d == 0.0
    assert i == 0.0
    obj = rec["per_threshold"][thr_id(0.5)]["object"]
    assert obj["computed"] and obj["zero_overlap_blobs"] >= 1


def test_threshold_keys_no_collision():
    assert thr_id(0.99) != thr_id(0.995)
    assert thr_id(0.995) == "0.995"
    assert thr_id(0.999) == "0.999"


def test_gt_component_hit_requires_pred_blob():
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[2:5, 2:6] = 1
    probs = np.zeros((8, 8), dtype=np.float32)
    probs[0, :10] = 0.99
    m05 = metrics_at_threshold(probs, gt, 0.5)
    assert m05["gt_components_hit"] == 0
    probs[2:5, 2:6] = 0.99
    m05b = metrics_at_threshold(probs, gt, 0.5)
    assert m05b["gt_components_hit"] == 1


def test_jsonl_duplicate_fails():
    path = Path(__file__).parent / "_tmp_dup.jsonl"
    path.write_text('{"sample_id":"a"}\n{"sample_id":"a"}\n', encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="duplicate"):
            load_jsonl_records(path, {"a", "b"})
    finally:
        path.unlink(missing_ok=True)


def test_jsonl_truncated_tail_recovery():
    path = Path(__file__).parent / "_tmp_trunc.jsonl"
    path.write_text('{"sample_id":"a","per_threshold":{}}\n{"sample_id":', encoding="utf-8")
    try:
        recs, meta = load_jsonl_records(path, {"a"}, allow_recover_tail=True)
        assert len(recs) == 1
        assert meta["truncated_tail"]
    finally:
        path.unlink(missing_ok=True)


def test_aggregate_cpu_only_no_torch_load():
    import scripts.retrain_eval as ev
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[2:5, 2:6] = 1
    probs = np.zeros((8, 8), dtype=np.float32)
    probs[2:5, 2:6] = 0.95
    rec = scene_record(
        sample_id="a", parent_scene_id="p", klass="oil", split="VAL",
        image_shape=gt.shape, total_pixels=64, scene_seconds=0.01,
        probs=probs, mask=gt,
    )
    path = Path(__file__).parent / "_tmp_agg.jsonl"
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    man = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "evaluation_id": "test",
        "required_sample_ids": ["a"],
    }
    path.with_name("eval_run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    out = Path(__file__).parent / "_tmp_agg_out.json"
    exp_dir = Path(__file__).parents[2] / "experiments/real_s1/20261105_a2_hardneg_seed42"
    try:
        def _boom(*_a, **_k):
            raise RuntimeError("torch.load forbidden in CPU aggregation")
        stub = ([], {"a"}, {"a": "p"})
        with mock.patch.object(ev, "val_rows_and_ids", return_value=stub):
            with mock.patch.object(ev.torch, "load", side_effect=_boom):
                with mock.patch.object(ev.torch.cuda, "is_available", return_value=False):
                    m = ev.aggregate_only(
                        "20261105_a2_hardneg_seed42", out, path,
                        check_a2=False, fixed_report_threshold=0.92,
                    )
                    assert m["complete"] is True
                    assert m["M1"]["global_at_report_thr"]["dice"] == 1.0
                    assert out.is_file()
    finally:
        path.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        path.with_name("eval_run_manifest.json").unlink(missing_ok=True)
        path.with_name("eval_aggregate_meta.json").unlink(missing_ok=True)


def test_a2_gate_schema_uses_passed():
    m = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "report_threshold": 0.92,
        "n_val_scenes": 386,
        "M1": {"global_at_report_thr": {"dice": 0.2054, "iou": 0.1145}},
    }
    g = reference_gate_a2(m)
    assert g["passed"] is True
    assert g["pass"] is True