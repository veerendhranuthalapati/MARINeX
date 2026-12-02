import argparse
import csv
import inspect
import numpy as np
import pytest

from ml.data.real.retrain_sampling import add_sampling_flags, choose_crop, train_zero_blobs


def test_retrain_sampling_defaults_off():
    parser = argparse.ArgumentParser()
    add_sampling_flags(parser)
    args = parser.parse_args([])
    assert (args.hardneg_blobs, args.hardneg_weight, args.lookalike_weight) == ("", 1., 1.)


def test_retrain_blobs_reject_val_and_false_train(tmp_path):
    path = tmp_path / "blobs.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "split", "class", "oil_overlap_frac"])
        writer.writeheader()
        for sid, split in [("a", "TRAIN"), ("b", "VAL"), ("c", "TRAIN")]:
            writer.writerow(dict(sample_id=sid, split=split, **{"class": "oil"}, oil_overlap_frac=0))
    rows, counts = train_zero_blobs(path, {"a": "TRAIN", "b": "VAL", "c": "LOCKED_TEST"})
    assert [r["sample_id"] for r in rows] == ["a"]
    assert counts["rejected_non_train"] == 2 and counts["val_used"] == 0


def test_retrain_weighted_crop_changes_frequency_and_keeps_branches():
    rng = np.random.RandomState(42)
    options = [[0, 0, 10, False], [0, 256, 0, True]]
    draws = [choose_crop(rng, positive=options, hard_negative=[], uniform=options,
                        positive_fraction=.5, hard_negative_fraction=.5,
                        height=512, width=512, tile=256, hardneg_weight=3., weighted=True)
             for _ in range(4000)]
    assert .71 < np.mean([x[0][3] for x in draws]) < .79
    assert .46 < np.mean([x[1] == "positive_window" for x in draws]) < .54


def test_retrain_full_val_only_in_finish():
    import scripts.real_s1_train as runner
    source = inspect.getsource(runner.train_experiment)
    assert source.count("_finish_full_val(") == 1
    finish = inspect.getsource(runner._finish_full_val)
    assert finish.count("full_val_evaluate(") == 1
    assert '"full_val_once_on_best"' in finish


def test_health_gate_timing_does_not_write_stop(tmp_path):
    from ml.training.retrain_campaign_control import health_gate
    exp = tmp_path / "v2_R1"
    (exp / "logs").mkdir(parents=True)
    (exp / "metrics.json").write_text(
        '{"epochs":[{"epoch":1,"epoch_seconds":9000,"val_seconds":2000},{"epoch":2,"epoch_seconds":3000,"val_seconds":1000}]}',
        encoding="utf-8",
    )
    (exp / "expected_sampling.json").write_text(
        '{"simulation_trustworthy_as_gate":false,"intervals":{}}', encoding="utf-8"
    )
    for ep in (1, 2):
        (exp / f"logs/sampling_epoch_{ep:02d}.json").write_text(
            '{"crops":7192,"positive_pixel_fraction":0.032,"by_class_draw":{'
            '"oil/positive_window":{"crops":1500},"oil/uniform":{"crops":1600},'
            '"lookalike/hard_negative":{"crops":1200},"lookalike/uniform":{"crops":1300},'
            '"no_oil/uniform":{"crops":1592}}}',
            encoding="utf-8",
        )
    result = health_gate(exp)
    assert result["pass_sampling"] is True
    assert result["timing_warnings"]
    assert not (exp / "STOP").exists()
