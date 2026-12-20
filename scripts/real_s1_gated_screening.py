"""Serial 15-epoch architecture screen, refusing launch without real SAR gate.

New run IDs only. Frozen B0 and previous screening runs are not modified.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from scripts.real_s1_fixed_overfit_gate import gate_passes, sha, write_json
from ml.training.retrain_runtime import JobLock, utcnow


def validate_gate(gate_path):
    gate = json.loads(gate_path.read_text())
    if not (gate.get('passed') is True and gate.get('status') == 'PASSED'
            and gate.get('protocol') == 'real_sar_fixed_crops_v1'
            and gate.get('passing_streak', 0) >= 2
            and gate_passes(gate.get('metrics', {}))):
        raise RuntimeError('Real SAR overfit gate has not passed; screening is blocked')
    if sha(gate_path.parent / 'model.pt') != gate['model_sha256']:
        raise RuntimeError('Overfit checkpoint identity changed')
    for key, path in [('manifest_sha256', 'data/manifests/REAL_S1_V2.csv'),
                      ('split_sha256', 'data/splits/real_s1_v2_split.json')]:
        if sha(ROOT / path) != gate[key]:
            raise RuntimeError('Dataset identity changed after overfit')
    return gate


def prepare_configs(campaign):
    """Identical objectives and budgets; only architecture changes."""
    templates = [('unet', 'b0_real_s1_unet_frozen.yaml'),
                 ('unetpp', 'b1_unetpp_v2_screening.yaml'),
                 ('segformer', 'b2_segformer_v2_screening.yaml')]
    jobs = []
    for name, template in templates:
        doc = yaml.safe_load((ROOT / 'configs/training/research' / template).read_text())
        doc.update(schema='real_s1_research_screening_v1', status='screening',
                   screening_architecture_id='SCREEN_' + name.upper(),
                   research_hypothesis='Matched 15-epoch architecture comparison with pos_weight=1; historical B0 is contextual only')
        run_id = '2026-12-08_screen15_' + name + '_pw1_seed42'
        doc['experiment_id_template'] = run_id
        doc['training'].update(epochs=15, patience=5, pos_weight=1., seeds=[42],
                               batch_size=2, grad_accumulation=1, amp=False,
                               selection='full_val', val_scenes_official=386)
        doc['thermal_guard'].update(pause_temperature_c=84, resume_temperature_c=78,
                                    hard_stop_temperature_c=90)
        path = campaign / (name + '.yaml')
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding='utf-8')
        command = [sys.executable, '-u', str(ROOT / 'scripts/real_s1_train.py'),
                   '--research-config', str(path), '--experiment', run_id,
                   '--experiments-root', str(ROOT / 'experiments/runs'), '--new',
                   '--selection', 'full_val', '--seed', '42', '--device', 'cuda',
                   '--epochs', '15', '--patience', '5', '--min-epochs-before-stop', '12',
                   '--lr', '.001', '--weight-decay', '.0001', '--batch-size', '2',
                   '--accum', '1', '--no-amp', '--crops', '4', '--tile', '256',
                   '--positive-fraction', '.5', '--pos-weight', '1', '--dice-mode', 'per_sample',
                   '--hard-negative-fraction', '0', '--brightness-db', '0', '--workers', '0',
                   '--thermal-pause-c', '84', '--thermal-resume-c', '78', '--thermal-emergency-c', '90',
                   '--train-cooldown-ms', '100', '--eval-chunk-size', '4',
                   '--eval-cooldown-ms', '100', '--campaign-v2', '--campaign-rng-checkpoint',
                   '--strict-oom']
        jobs.append(dict(run_id=run_id, config=str(path), config_sha256=sha(path),
                         command=command, status='PENDING'))
    return jobs


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--gate', required=True, type=Path)
    ap.add_argument('--campaign-dir', required=True, type=Path)
    args = ap.parse_args()
    validate_gate(args.gate)
    campaign = args.campaign_dir.resolve()
    campaign.mkdir(parents=True, exist_ok=False)
    state = dict(status='PREFLIGHT', started=utcnow(), gate=str(args.gate.resolve()),
                 gate_sha256=sha(args.gate), jobs=prepare_configs(campaign))
    state_path = campaign / 'state.json'
    write_json(state_path, state)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    try:
        with JobLock(ROOT / 'experiments/runs/.screen15_queue.lock', Path(__file__).name):
            for job in state['jobs']:
                if (campaign / 'STOP_QUEUE').exists():
                    state['status'] = 'STOPPED'
                    break
                validate_gate(args.gate)
                if sha(args.gate) != state['gate_sha256'] or sha(job['config']) != job['config_sha256']:
                    raise RuntimeError('Gate or screening configuration changed')
                out_dir = ROOT / 'experiments/runs' / job['run_id']
                if out_dir.exists():
                    raise RuntimeError('Refusing to overwrite existing run ' + job['run_id'])
                job.update(status='RUNNING', started=utcnow())
                state['status'] = 'RUNNING'
                write_json(state_path, state)
                with (campaign / (job['run_id'] + '.log')).open('w', encoding='utf-8') as fh:
                    child = subprocess.Popen(job['command'], cwd=ROOT, env=env,
                                             stdout=fh, stderr=subprocess.STDOUT,
                                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                    job['pid'] = child.pid
                    write_json(state_path, state)
                    code = child.wait()
                job.update(exit_code=code, finished=utcnow())
                if code != 0:
                    raise RuntimeError('Trainer failed: ' + job['run_id'])
                cfg = yaml.safe_load((out_dir / 'config.yaml').read_text())
                if (cfg['val_scenes'] != 386 or cfg['train_images'] != 1797
                        or cfg['selection'] != 'full_val' or cfg.get('val_sample_ids') != 'FULL_VAL'):
                    raise RuntimeError('Full dataset protocol violated')
                history = list(csv.DictReader((out_dir / 'history.csv').open()))
                epochs = [int(row['epoch']) for row in history]
                if len(epochs) != len(set(epochs)) or not 12 <= max(epochs) <= 15:
                    raise RuntimeError('Screening epoch budget/history violated')
                for epoch in epochs:
                    summary = json.loads((out_dir / 'val' / ('epoch_%02d_summary.json' % epoch)).read_text())
                    if summary['n_scenes'] != 386:
                        raise RuntimeError('Incomplete validation: ' + job['run_id'])
                if not (out_dir / 'DONE').is_file():
                    raise RuntimeError('Missing trainer completion marker')
                job['status'] = 'COMPLETED'
                write_json(state_path, state)
            else:
                state['status'] = 'COMPLETED'
        write_json(state_path, state)
        return 0
    except BaseException as exc:
        state.update(status='HALTED', error=repr(exc))
        write_json(state_path, state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
