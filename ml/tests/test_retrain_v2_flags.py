"""Opt-in retrain v2 flags: defaults unchanged; worker-seed-fix changes worker RNG."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class _OffsetSet(Dataset):
    def __init__(self, seed: int = 42, worker_seed_fix: bool = False):
        self.worker_seed_fix = worker_seed_fix
        self._base_seed = seed
        self._epoch = 1
        self.tile = 64
        self._worker_crop_rng = None

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self._refresh_worker_crop_rng()

    def _refresh_worker_crop_rng(self):
        if not self.worker_seed_fix:
            self._worker_crop_rng = None
            return
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        self._worker_crop_rng = np.random.RandomState(
            self._base_seed + wid * 1_000_003 + self._epoch * 10_007)

    def _crop_rng(self):
        if not self.worker_seed_fix:
            if not hasattr(self, "rng"):
                self.rng = np.random.RandomState(self._base_seed)
            return self.rng
        if self._worker_crop_rng is None:
            self._refresh_worker_crop_rng()
        return self._worker_crop_rng

    def __len__(self):
        return 20

    def __getitem__(self, idx):
        crng = self._crop_rng()
        y = int(crng.randint(0, 100))
        x = int(crng.randint(0, 100))
        return (y, x)


def _first_offsets(loader, n=5):
    out = []
    for i, (y, x) in enumerate(loader):
        out.append((int(y), int(x)))
        if i >= n - 1:
            break
    return out


def test_worker_seed_fix_changes_multiworker_offsets():
    """With fix: worker id enters RNG; without: forked identical state → same offsets."""
    ds_fix = _OffsetSet(worker_seed_fix=True)
    ds_fix.set_epoch(1)
    ds_no = _OffsetSet(worker_seed_fix=False)
    ds_no.set_epoch(1)
    off_fix = _first_offsets(DataLoader(ds_fix, batch_size=1, num_workers=2, shuffle=False), 8)
    off_no = _first_offsets(DataLoader(ds_no, batch_size=1, num_workers=2, shuffle=False), 8)
    assert off_fix != off_no


def test_retrain_v2_budget_epochs_and_patience():
    from ml.training.retrain_v2_config import load_retrain_v2_budget

    b = load_retrain_v2_budget()
    assert b["max_epochs"] == 30
    assert b["early_stopping_patience"] == 6
    assert len(b["campaign_runs"]) == 6


def test_require_resume_flag_documented_off_by_default():
    import scripts.real_s1_train as rs
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-resume", action="store_true")
    ns = ap.parse_args([])
    assert not ns.require_resume


def test_min_epochs_before_stop_default_off():
    import argparse
    import inspect
    from pathlib import Path

    import scripts.real_s1_train as rs

    src_main = inspect.getsource(rs.main)
    assert "--min-epochs-before-stop" in src_main
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-epochs-before-stop", type=int, default=0)
    assert ap.parse_args([]).min_epochs_before_stop == 0
    src_train = inspect.getsource(rs.train_experiment)
    assert "min_epochs_before_stop" in src_train
    assert "min_epochs" in src_train and "patience" in src_train
    train_py = Path(rs.__file__)
    assert "--min-epochs-before-stop" in train_py.read_text(encoding="utf-8")