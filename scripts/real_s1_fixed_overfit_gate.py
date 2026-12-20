"""TRAIN-only real SAR memorization gate; never a validation benchmark.

Freeze actual production-loader crops once, then train and evaluate those exact
crops. This deliberately differs from the older random-crop/full-raster test.
No architecture screening is launched by this script.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from ml.data.real.dataset import RealS1Dataset, available_rows, default_cache_dir
from ml.data.real.scene import assert_no_leakage
from ml.data.real.storage import data_root
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.models.registry import build_model
from ml.training.thermal_guard import ThermalGuard, ThermalGuardConfig
from scripts.real_s1_train import BCEWithDiceLoss


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate_passes(metrics):
    """Fail closed: both oil fidelity and BOTH negative classes are required."""
    try:
        values = [metrics['global']['dice'], metrics['oil_mean_dice'],
                  metrics['lookalike']['false_positive_rate'],
                  metrics['no_oil']['false_positive_rate']]
        return bool(all(np.isfinite(v) for v in values)
                    and values[0] >= .90 and values[1] >= .90
                    and values[2] <= .01 and values[3] <= .01
                    and metrics['positive_crops'] > 0
                    and metrics['negative_crop_counts']['lookalike'] > 0
                    and metrics['negative_crop_counts']['no_oil'] > 0)
    except (KeyError, TypeError):
        return False


def evaluate(model, samples, device, guard):
    model.eval()
    counts = {k: dict(tp=0, fp=0, fn=0, tn=0) for k in ['global', 'oil', 'lookalike', 'no_oil']}
    oil_dices, individual = [], []
    negatives = dict(lookalike=0, no_oil=0)
    with torch.no_grad():
        for x, y, meta in samples:
            guard.gate()
            prob = torch.sigmoid(model(x[None].to(device)))[0, 0].cpu().numpy()
            if not np.isfinite(prob).all():
                raise ValueError('nonfinite predictions')
            c = confusion_counts(y[0].numpy(), prob >= .5)
            for key in ['global', meta['klass']]:
                for name in c:
                    counts[key][name] += c[name]
            m = pixel_metrics_from_counts(**c)
            individual.append(dict(sample_id=meta['sample_id'], klass=meta['klass'], **m))
            if meta['klass'] == 'oil':
                if y.sum() <= 0:
                    raise ValueError('oil diagnostic crop must contain oil')
                oil_dices.append(m['dice'])
            else:
                negatives[meta['klass']] += 1
    result = {k: pixel_metrics_from_counts(**v) for k, v in counts.items()}
    result.update(oil_mean_dice=float(np.mean(oil_dices)), positive_crops=len(oil_dices),
                  negative_crop_counts=negatives, per_crop=individual)
    return result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--epochs', type=int, default=200)
    args = ap.parse_args()
    if Path(args.run_id).name != args.run_id:
        raise ValueError('run-id must be a directory name')
    run = ROOT / 'experiments/runs' / args.run_id
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / 'gate.json', dict(passed=False, status='PREPARING', protocol='real_sar_fixed_crops_v1'))
    guard = None
    start = time.monotonic()
    try:
        torch.set_num_threads(2)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for this bounded diagnostic')
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        manifest = ROOT / 'data/manifests/REAL_S1_V2.csv'
        split_path = ROOT / 'data/splits/real_s1_v2_split.json'
        hashes = dict(manifest_sha256=sha(manifest), split_sha256=sha(split_path))
        frozen = yaml.safe_load((ROOT / 'configs/training/research/b0_real_s1_unet_frozen.yaml').read_text())
        for key, value in hashes.items():
            if value != frozen['dataset'][key]:
                raise ValueError('frozen dataset hash mismatch: ' + key)
        split = json.loads(split_path.read_text())
        assert_no_leakage(split)
        sm = {}
        for name, ids in split['splits'].items():
            for sid in ids:
                if sid in sm:
                    raise ValueError('sample split overlap')
                sm[sid] = name.upper()
        rows = available_rows(manifest, split_json=split_path, strict=True)
        chosen = []
        for klass, n in [('oil', 10), ('lookalike', 5), ('no_oil', 5)]:
            pool = sorted([r for r in rows if sm.get(r.sample_id) == 'TRAIN' and r.klass == klass],
                          key=lambda r: r.sample_id)
            if len(pool) < n:
                raise ValueError('missing diagnostic class')
            chosen.extend(pool[:n])
        config = dict(protocol='real_sar_fixed_crops_v1', dataset_version='REAL_S1_V2',
                      seed=42, model='UNetBaseline', base_features=32, tile=256,
                      scenes=20, crops_per_scene=2, batch_size=4, epochs_max=args.epochs,
                      optimizer='AdamW', lr=.001, weight_decay=.0001, pos_weight=1.,
                      loss='BCEWithDiceLoss', dice_mode='per_sample', augment=False,
                      amp=False, threshold=.5, required_global_dice=.90,
                      required_oil_mean_dice=.90, max_negative_class_fpr=.01,
                      consecutive_passing_evaluations=2, eval_every=5,
                      scope='TRAIN frozen crops only; NOT full-raster or VAL performance',
                      wall_budget_seconds=1800, **hashes)
        (run / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        write_json(run / 'metadata.json', dict(config, git_commit=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            script_sha256=sha(__file__), torch_version=torch.__version__,
            gpu=torch.cuda.get_device_name(0), scene_ids=[r.sample_id for r in chosen]))
        ds = RealS1Dataset(chosen, ['TRAIN'], tile=256, split_map=sm, augment=False,
                           seed=42, crops_per_image=2, positive_fraction=1.,
                           cache_dir=default_cache_dir(), cache_max=2)
        if len(ds.items) != 20:
            raise ValueError('not all diagnostic scenes are locally available')
        samples = []
        for i in range(len(ds)):
            x, y, meta = ds[i]
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError('nonfinite input')
            if x.shape != (2, 256, 256) or y.shape != (1, 256, 256):
                raise ValueError('unexpected input shape')
            if not set(y.unique().tolist()) <= {0., 1.}:
                raise ValueError('mask is not binary')
            if meta['klass'] == 'oil' and y.sum() == 0:
                raise ValueError('positive-aware crop contains no oil')
            if meta['klass'] != 'oil' and y.sum() != 0:
                raise ValueError('negative scene has positive mask')
            samples.append((x.clone(), y.clone(), meta.copy()))
        del ds
        artifact = data_root() / 'processed/diagnostics' / args.run_id
        artifact.mkdir(parents=True, exist_ok=False)
        torch.save(samples, artifact / 'fixed_crops.pt')
        write_json(run / 'fixed_crops.json', dict(path=str(artifact / 'fixed_crops.pt'),
                  sha256=sha(artifact / 'fixed_crops.pt'), n_crops=len(samples),
                  scene_ids=[s[2]['sample_id'] for s in samples]))
        print('Frozen 40 REAL SAR crops from 20 TRAIN scenes; no VAL/TEST pixels read', flush=True)
        model = build_model('unet', in_channels=2, num_classes=1, base_features=32).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        loss_fn = BCEWithDiceLoss(pos_weight=1., dice_mode='per_sample').cuda()
        thermal = ThermalGuardConfig(pause_temperature_c=84, resume_temperature_c=78,
                                     hard_stop_temperature_c=90)
        thermal.validate()
        guard = ThermalGuard(thermal, run / 'logs', log=lambda msg: print(msg, flush=True))
        guard.start()
        guard.poll_once()
        guard.gate()
        history, streak, step = [], 0, 0
        last_metrics = None
        status = 'FAILED_BUDGET'
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            order = torch.randperm(len(samples)).tolist()
            for offset in range(0, len(order), 4):
                guard.set_training_context(epoch=epoch, global_step=step)
                guard.gate()
                batch = [samples[i] for i in order[offset:offset+4]]
                x = torch.stack([s[0] for s in batch]).cuda()
                y = torch.stack([s[1] for s in batch]).cuda()
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
                step += 1
                time.sleep(.025)
            rec = dict(epoch=epoch, loss=float(np.mean(losses)), global_step=step)
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                last_metrics = evaluate(model, samples, 'cuda', guard)
                passed = gate_passes(last_metrics)
                streak = streak + 1 if passed else 0
                rec.update(metrics=last_metrics, criteria_passed=passed, passing_streak=streak)
                torch.save(dict(model_state_dict=model.state_dict(), optimizer_state_dict=opt.state_dict(),
                                epoch=epoch, config=config, metrics=last_metrics), run / 'model.pt')
                print('epoch=%d loss=%.4f dice=%.4f oil_mean=%.4f look_fpr=%.5f sea_fpr=%.5f streak=%d temp=%s' % (
                    epoch, rec['loss'], last_metrics['global']['dice'], last_metrics['oil_mean_dice'],
                    last_metrics['lookalike']['false_positive_rate'],
                    last_metrics['no_oil']['false_positive_rate'], streak, guard.temp), flush=True)
            history.append(rec)
            write_json(run / 'metrics.json', dict(history=history, thermal=guard.stats()))
            if streak >= 2:
                status = 'PASSED'
                break
            if time.monotonic() - start > config['wall_budget_seconds']:
                break
        guard.gate()
        result = dict(passed=status == 'PASSED', status=status, protocol=config['protocol'],
                      scope=config['scope'], epoch=epoch, global_step=step, metrics=last_metrics,
                      passing_streak=streak, model_sha256=sha(run / 'model.pt'),
                      elapsed_seconds=round(time.monotonic()-start, 2), thermal=guard.stats(), **hashes)
        write_json(run / 'gate.json', result)
        print(json.dumps({k: v for k, v in result.items() if k != 'metrics'}), flush=True)
        return 0 if result['passed'] else 2
    except BaseException as exc:
        write_json(run / 'gate.json', dict(passed=False, status='ERROR', error=repr(exc)))
        raise
    finally:
        if guard is not None:
            guard.close()


if __name__ == '__main__':
    raise SystemExit(main())
