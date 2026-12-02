"""Regression tests from training_review_2026-12-02 evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from ml.evaluation.retrain_eval_core import (
    m3_false_alarms,
    m6_oil_recall,
    repair_jsonl_to_last_valid,
    scene_record,
    thr_id,
)


def test_review_4x4_false_alarm_at_092_not_zero():
    gt = np.zeros((4, 4), dtype=np.uint8)
    probs = np.zeros((4, 4), dtype=np.float32)
    probs[:, :] = 0.99
    rec = scene_record(
        sample_id="look_1", parent_scene_id="p", klass="lookalike", split="VAL",
        image_shape=gt.shape, total_pixels=16, scene_seconds=0.0,
        probs=probs, mask=gt, thr_grid=(0.92,), object_thr_grid=(0.92,),
    )
    obj = rec["per_threshold"][thr_id(0.92)]["object"]
    assert obj["computed"] is True
    assert obj["pred_blobs_ge10"] == 1
    assert obj["zero_overlap_blobs"] == 1
    m3 = m3_false_alarms([rec], 0.92)
    assert m3["lookalike"] == 1.0


def test_localized_scene_recall_eligible_only():
    def rec_hit():
        gt = np.zeros((8, 8), dtype=np.uint8)
        gt[2:5, 2:6] = 1
        probs = np.zeros((8, 8), dtype=np.float32)
        probs[2:5, 2:6] = 0.99
        return scene_record(
            sample_id="oil_hit", parent_scene_id="p", klass="oil", split="VAL",
            image_shape=gt.shape, total_pixels=64, scene_seconds=0.0,
            probs=probs, mask=gt, thr_grid=(0.5,), object_thr_grid=(0.5,),
        )

    def rec_tiny():
        gt = np.zeros((8, 8), dtype=np.uint8)
        gt[0, 0:4] = 1
        probs = np.zeros((8, 8), dtype=np.float32)
        return scene_record(
            sample_id="oil_tiny", parent_scene_id="p", klass="oil", split="VAL",
            image_shape=gt.shape, total_pixels=64, scene_seconds=0.0,
            probs=probs, mask=gt, thr_grid=(0.5,), object_thr_grid=(0.5,),
        )

    m6 = m6_oil_recall([rec_hit(), rec_tiny()], 0.5)
    assert m6["localized_scene_recall_eligible_denominator"] == 1
    assert m6["localized_scene_recall"] == 1.0


def test_repair_jsonl_then_resume(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"sample_id":"a","per_threshold":{}}\n{"sample_id":"b",', encoding="utf-8")
    info = repair_jsonl_to_last_valid(path)
    assert info["repaired"] is True
    lines = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    assert len(lines) == 1
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"sample_id": "b", "per_threshold": {}}) + "\n")
    lines = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    assert len(lines) == 2