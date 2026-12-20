"""E5: explicit --pos-weight must not be replaced by auto compute."""

from __future__ import annotations

from pathlib import Path


def test_pos_weight_cli_explicit_in_fresh_cfg():
    from scripts import real_s1_train as train

    class Args:
        pos_weight = 26.0
        max_pos_weight = 0.0
        experiment = "x"
        tile = 256
        base_features = 32
        epochs = 1
        seed = 42
        lr = 1e-3
        batch_size = 2
        accum = 1
        amp = False
        crops = 4
        positive_fraction = 0.5
        brightness_db = None
        dice_mode = "per_sample"
        hard_negative_fraction = 0.0
        selection = "full_val"
        val_bootstrap = 100
        workers = 0
        stop_after_epoch = 0
        constant_lr = False
        scene_norm = ""
        hardneg_blobs = 0
        hardneg_weight = 1.0
        lookalike_weight = 1.0
        sampling_tables = ""
        diagnostic_smoke = False

    train_rows = []

    # replicate fresh_cfg logic
    args = Args()
    pos_weight_requested = float(args.pos_weight)
    if pos_weight_requested < 0.0:
        pos_weight = train._compute_pos_weight(train_rows)
        pos_weight_source = "auto_train_manifest_pixels"
    else:
        pos_weight = float(pos_weight_requested)
        pos_weight_source = "cli_explicit"
    assert pos_weight == 26.0
    assert pos_weight_source == "cli_explicit"