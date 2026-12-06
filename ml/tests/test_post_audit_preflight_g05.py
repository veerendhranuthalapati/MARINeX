import json
from pathlib import Path

from ml.training.post_audit_preflight import _reference_gate


def test_reference_gate_uses_top_level_report_threshold():
    metrics = {
        "report_threshold": 0.92,
        "n_val_scenes": 386,
        "checkpoint_sha256": "e446c7dd9e48c287fab629395c4deae08c5045544214bcd672eafc01232e96a2",
        "M1": {"global_at_report_thr": {"dice": 0.20541343437905413, "iou": 0.1144628174055114}},
        "a2_gate": {"passed": True},
    }
    ok, reasons = _reference_gate(
        metrics,
        dice_exp=0.2054,
        iou_exp=0.1145,
        thr=0.92,
        expected_ckpt_sha=metrics["checkpoint_sha256"],
    )
    assert ok, reasons


def test_reference_gate_rejects_nested_threshold_only():
    metrics = {
        "n_val_scenes": 386,
        "checkpoint_sha256": "e446c7dd9e48c287fab629395c4deae08c5045544214bcd672eafc01232e96a2",
        "M1": {
            "global_at_report_thr": {
                "threshold": 0.92,
                "dice": 0.20541343437905413,
                "iou": 0.1144628174055114,
            }
        },
    }
    ok, reasons = _reference_gate(
        metrics,
        dice_exp=0.2054,
        iou_exp=0.1145,
        thr=0.92,
        expected_ckpt_sha=metrics["checkpoint_sha256"],
    )
    assert not ok
    assert any("report_threshold" in r for r in reasons)


def test_reference_gate_rejects_missing_report_threshold():
    metrics = {
        "n_val_scenes": 386,
        "checkpoint_sha256": "e446c7dd9e48c287fab629395c4deae08c5045544214bcd672eafc01232e96a2",
        "M1": {"global_at_report_thr": {"dice": 0.20541343437905413, "iou": 0.1144628174055114}},
    }
    ok, reasons = _reference_gate(
        metrics,
        dice_exp=0.2054,
        iou_exp=0.1145,
        thr=0.92,
        expected_ckpt_sha=metrics["checkpoint_sha256"],
    )
    assert not ok
    assert any("report_threshold" in r for r in reasons)