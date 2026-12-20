import json
import pytest
from scripts.real_s1_fixed_overfit_gate import gate_passes


def valid_metrics():
    return dict(global_ignored=0, **{'global': {'dice': .95}}, oil_mean_dice=.94,
                lookalike={'false_positive_rate': .005}, no_oil={'false_positive_rate': .003},
                positive_crops=20, negative_crop_counts={'lookalike': 10, 'no_oil': 10})


def test_good_oil_dice_does_not_hide_negative_false_alarms():
    metrics = valid_metrics()
    assert gate_passes(metrics)
    metrics['lookalike']['false_positive_rate'] = .2
    assert not gate_passes(metrics)


def test_gate_requires_both_negative_classes_and_finite_metrics():
    for klass in ['lookalike', 'no_oil']:
        metrics = valid_metrics()
        metrics['negative_crop_counts'][klass] = 0
        assert not gate_passes(metrics)
    metrics = valid_metrics()
    metrics['oil_mean_dice'] = float('nan')
    assert not gate_passes(metrics)
    assert not gate_passes({})


def test_large_oil_crops_cannot_hide_poor_average_crop_dice():
    metrics = valid_metrics()
    metrics['oil_mean_dice'] = .3
    assert not gate_passes(metrics)


def test_screening_refuses_failed_or_incomplete_gate(tmp_path):
    from scripts.real_s1_gated_screening import validate_gate
    path = tmp_path / 'gate.json'
    for result in [{}, {'passed': False}, {'passed': True, 'status': 'PASSED',
                    'protocol': 'real_sar_fixed_crops_v1', 'passing_streak': 1,
                    'metrics': valid_metrics()}]:
        path.write_text(json.dumps(result))
        with pytest.raises(RuntimeError, match='blocked'):
            validate_gate(path)


def test_screening_commands_use_full_val_and_same_budget(tmp_path):
    from scripts.real_s1_gated_screening import prepare_configs
    from scripts.real_s1_train import parse_args
    import yaml
    jobs = prepare_configs(tmp_path)
    assert len(jobs) == 3
    for job in jobs:
        args = parse_args(job['command'][3:])
        cfg = yaml.safe_load(open(job['config'], encoding='utf-8'))
        assert args.epochs == cfg['training']['epochs'] == 15
        assert args.min_epochs_before_stop == 12
        assert args.selection == 'full_val'
        assert not args.tiny and not args.diagnostic_smoke
        assert args.val_max_scenes == 0 and args.val_epoch_subset == 0
        assert cfg['training']['val_scenes_official'] == 386
        assert args.pos_weight == cfg['training']['pos_weight'] == 1.
        assert args.thermal_emergency_c <= 90
