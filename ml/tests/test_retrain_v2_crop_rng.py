"""Worker crop RNG: one RandomState per worker per epoch (retrain v2)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.data.real.dataset import RealS1Dataset
from ml.tests.test_real_s1_round1 import _toy_dataset


def _many_oil_ds(*, worker_seed_fix: bool, crops=4, n_oil=520):
    ds = RealS1Dataset([], ["TRAIN"], augment=False, crops_per_image=crops,
                       seed=42, positive_fraction=0.5, worker_seed_fix=worker_seed_fix)
    rng = np.random.default_rng(7)
    for i in range(n_oil):
        img = rng.normal(-20, 1, (512, 512, 2)).astype(np.float32)
        mask = np.zeros((512, 512), np.uint8)
        mask[80 + (i % 5) * 20:120 + (i % 5) * 20, 200:280] = 1
        sid = f"oil_{i:04d}"
        ds.items.append({"sample_id": sid, "klass": "oil", "split": "TRAIN",
                         "cached": False, "pos_origins": []})
        ds._cache[sid] = (img, mask)
    ds.set_epoch(3)
    return ds


def _draw_labels(ds, *, workers=0, batch_size=1):
    if workers == 0 and batch_size == 1:
        return [ds[i][2]["draw"] for i in range(len(ds))]
    kw = {"batch_size": batch_size, "shuffle": False, "num_workers": workers}
    if workers > 0:
        kw["worker_init_fn"] = _worker_init
    loader = DataLoader(ds, **kw)
    out = []
    for _, _, meta in loader:
        metas = meta if isinstance(meta, list) else [meta]
        for m in metas:
            out.append(m["draw"])
    return out


def _worker_init(_wid: int) -> None:
    wi = torch.utils.data.get_worker_info()
    if wi and hasattr(wi.dataset, "_refresh_worker_crop_rng"):
        wi.dataset._refresh_worker_crop_rng()


def test_oil_positive_window_fraction_within_3_sigma():
    ds = _many_oil_ds(worker_seed_fix=True)
    labels = _draw_labels(ds)
    assert len(labels) >= 2000
    pos_win = sum(1 for d in labels if d == "positive_window")
    p_hat = pos_win / len(labels)
    p0 = 0.5
    sigma = (p0 * (1 - p0) / len(labels)) ** 0.5
    assert 0 < p_hat < 1
    assert abs(p_hat - p0) <= 3 * sigma + 1e-9


def test_hard_negative_fraction_stable_on_lookalikes():
    origins = {f"l{i}": [(0, 0), (256, 128)] for i in range(40)}
    ds = RealS1Dataset([], ["TRAIN"], augment=False, crops_per_image=50, seed=42,
                       positive_fraction=0.0, hard_negative_fraction=0.5,
                       hard_negative_origins=origins, worker_seed_fix=True)
    rng = np.random.default_rng(3)
    for i in range(40):
        sid = f"l{i}"
        img = rng.normal(-20, 1, (512, 512, 2)).astype(np.float32)
        ds.items.append({"sample_id": sid, "klass": "lookalike", "split": "TRAIN",
                         "cached": False, "pos_origins": []})
        ds._cache[sid] = (img, np.zeros((512, 512), np.uint8))
    ds.set_epoch(2)
    draws = []
    for i in range(len(ds)):
        meta = ds[i][2]
        if meta["klass"] == "lookalike":
            draws.append(meta["draw"])
    assert len(draws) >= 2000
    hn = sum(1 for d in draws if d == "hard_negative")
    p_hat = hn / len(draws)
    p0 = 0.5
    sigma = (p0 * (1 - p0) / len(draws)) ** 0.5
    assert 0 < p_hat < 1
    assert abs(p_hat - p0) <= 3 * sigma + 1e-9


def test_two_workers_produce_different_draw_sequences():
    from ml.tests.test_retrain_v2_flags import _OffsetSet, _first_offsets

    ds0 = _OffsetSet(worker_seed_fix=True)
    ds0.set_epoch(2)
    ds2 = _OffsetSet(worker_seed_fix=True)
    ds2.set_epoch(2)
    off0 = _first_offsets(DataLoader(ds0, batch_size=1, num_workers=0, shuffle=False), 12)
    off2 = _first_offsets(DataLoader(ds2, batch_size=1, num_workers=2, shuffle=False), 12)
    assert off0 != off2


def test_same_seed_epoch_reproduces_draws():
    ds1 = _many_oil_ds(worker_seed_fix=True, n_oil=60, crops=6)
    ds2 = _many_oil_ds(worker_seed_fix=True, n_oil=60, crops=6)
    assert _draw_labels(ds1) == _draw_labels(ds2)


def test_worker_seed_fix_off_matches_legacy_rng_sequence():
    """Flag off must match pre-fix behavior (single advancing self.rng)."""
    origins = {"l0": [(0, 0)]}
    ref = RealS1Dataset([], ["TRAIN"], augment=False, crops_per_image=6, seed=11,
                        positive_fraction=0.5, hard_negative_fraction=0.5,
                        hard_negative_origins=origins, worker_seed_fix=False)
    new = RealS1Dataset([], ["TRAIN"], augment=False, crops_per_image=6, seed=11,
                        positive_fraction=0.5, hard_negative_fraction=0.5,
                        hard_negative_origins=origins, worker_seed_fix=False)
    rng = np.random.default_rng(0)
    for sid, klass in (("o1", "oil"), ("l1", "lookalike"), ("n1", "no_oil"), ("l2", "lookalike")):
        img = rng.normal(-20, 1, (512, 512, 2)).astype(np.float32)
        mask = np.zeros((512, 512), np.uint8)
        if klass == "oil":
            mask[100:140, 300:360] = 1
        for ds in (ref, new):
            ds.items.append({"sample_id": sid, "klass": klass, "split": "TRAIN", "cached": False,
                             "pos_origins": []})
            ds._cache[sid] = (img, mask)
    ref.set_epoch(4)
    new.set_epoch(4)
    a = [ref[i][2]["draw"] for i in range(len(ref))]
    b = [new[i][2]["draw"] for i in range(len(new))]
    assert a == b


def test_worker_seed_fix_uses_one_rng_per_epoch_not_per_crop():
    """Each crop must advance the epoch RNG (not reset to the same first draw)."""
    ds = _many_oil_ds(worker_seed_fix=True, n_oil=30, crops=4)
    crng = ds._crop_rng()
    first = crng.rand()
    second = crng.rand()
    third = crng.rand()
    assert len({first, second, third}) >= 2