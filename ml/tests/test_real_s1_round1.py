"""Round-1 corrections: A1 Dice bookkeeping, full-VAL protocol, GPU safety, A2 sampler."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def rst():
    spec = importlib.util.spec_from_file_location("real_s1_train", ROOT / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _batch(seed=0, B=4, H=32, W=32):
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(B, 1, H, W, generator=g, dtype=torch.float64) * 2.0)
    targets = torch.zeros(B, 1, H, W, dtype=torch.float64)
    targets[0, :, 4:14, 5:20] = 1.0   # positive crop
    targets[2, :, 20:30, 0:9] = 1.0   # positive crop; crops 1 and 3 are empty
    return logits, targets


def _grads(loss_fn, logits, targets):
    x = logits.clone().requires_grad_(True)
    loss = loss_fn(x, targets)
    loss.backward()
    return loss.detach(), x.grad.detach(), loss_fn.last.clone()


# --------------------------------------------------------------------------- #
# A1
# --------------------------------------------------------------------------- #
def test_a1_positive_crop_gradients_identical_and_empty_crops_zero(rst):
    logits, targets = _batch()
    old = rst.BCEWithDiceLoss(pos_weight=69.91, dice_mode="per_sample").double()
    new = rst.BCEWithDiceLoss(pos_weight=69.91, dice_mode="positive_only").double()
    l_old, g_old, c_old = _grads(old, logits, targets)
    l_new, g_new, c_new = _grads(new, logits, targets)
    pos = [0, 2]
    emp = [1, 3]
    # 1) gradients on positive crops are identical (same B normalisation)
    assert torch.equal(g_old[pos], g_new[pos]), (g_old[pos] - g_new[pos]).abs().max()
    # 2) BCE (all crops) unchanged: on empty crops the new gradient is pure BCE
    bce_only = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([69.91], dtype=torch.float64))
    xb = logits.clone().requires_grad_(True)
    bce_only(xb, targets).backward()
    assert torch.allclose(g_new[emp], xb.grad[emp], rtol=0, atol=1e-18)
    # 3) empty crops contribute exactly 0 to the new Dice term ...
    assert c_new[2] > 0.0  # (the empty term is still *measured* for logging)
    eps = rst.BCEWithDiceLoss.DICE_EPS
    probs = torch.sigmoid(logits)
    S = probs[emp].sum(dim=(1, 2, 3))
    expected_empty = (S / (S + eps)).sum() / 4
    assert abs(c_old[2].item() - expected_empty.item()) <= 1e-6 * expected_empty.item()  # logged in fp32
    assert abs(c_new[2].item() - c_old[2].item()) <= 1e-7
    # ... so old - new loss is exactly that constant, and the old gradient on
    # empty crops differs from pure BCE only by eps/(S+eps)^2-sized terms
    assert torch.allclose(l_old - l_new, expected_empty, rtol=0, atol=1e-12)
    diff = (g_old[emp] - g_new[emp]).abs().max().item()
    bound = (eps / (S.min() + eps) ** 2).item() / 4 * 0.25  # * max sigmoid'(x)
    assert diff <= bound * 1.0001


def test_a1_per_sample_mode_is_the_exact_baseline_expression(rst):
    logits, targets = _batch(seed=3)
    fn = rst.BCEWithDiceLoss(pos_weight=69.91, dice_mode="per_sample").double()
    got = fn(logits, targets)
    bce = fn.bce(logits, targets)  # same pos_weight buffer as the module
    p = torch.sigmoid(logits)
    num = 2.0 * (p * targets).sum(dim=(1, 2, 3)) + 1e-6
    den = (p + targets).sum(dim=(1, 2, 3)) + 1e-6
    legacy = bce + (1.0 - (num / den).mean())
    assert torch.equal(got, legacy)


def test_a1_all_empty_batch_has_zero_dice_and_finite_grad(rst):
    logits, _ = _batch(seed=5)
    targets = torch.zeros_like(logits)
    fn = rst.BCEWithDiceLoss(pos_weight=10.0, dice_mode="positive_only").double()
    x = logits.clone().requires_grad_(True)
    loss = fn(x, targets)
    loss.backward()
    assert fn.last[1].item() == 0.0
    assert torch.isfinite(x.grad).all()


def test_a1_identical_positive_crops_regardless_of_batch_composition(rst):
    """Same positive crop, batched with different empty crops: per-crop
    gradient identical under positive_only, and identical to per_sample."""
    logits, targets = _batch(seed=7)
    l2, t2 = logits.clone(), targets.clone()
    l2[[1, 3]] = torch.randn_like(l2[[1, 3]]) * 5  # different empty crops
    fn = rst.BCEWithDiceLoss(pos_weight=0.0, dice_mode="positive_only").double()
    old = rst.BCEWithDiceLoss(pos_weight=0.0, dice_mode="per_sample").double()
    _, g_a, _ = _grads(fn, logits, targets)
    _, g_b, _ = _grads(fn, l2, t2)
    _, g_c, _ = _grads(old, l2, t2)
    assert torch.equal(g_a[[0, 2]], g_b[[0, 2]])
    assert torch.equal(g_b[[0, 2]], g_c[[0, 2]])


# --------------------------------------------------------------------------- #
# metric primitives + full-VAL summary
# --------------------------------------------------------------------------- #
def test_threshold_confusion_counts_match_direct_comparison():
    from ml.evaluation.metrics import confusion_counts, threshold_confusion_counts
    from ml.evaluation.real_s1_val import THRESHOLDS
    rng = np.random.default_rng(0)
    p = rng.random((64, 64)).astype(np.float32)
    p.ravel()[:50] = np.float32(0.65)  # values exactly on a threshold
    p.ravel()[50:60] = np.float32(0.5)
    y = rng.random((64, 64)) < 0.1
    got = threshold_confusion_counts(y, p, THRESHOLDS)
    for j, t in enumerate(THRESHOLDS):
        ref = confusion_counts(y, p >= t)  # the trainer's rule
        assert list(got[j]) == [ref["tp"], ref["fp"], ref["fn"], ref["tn"]], t


def test_operating_point_reports_unreachable_honestly():
    from ml.evaluation.metrics import operating_point_at_min_precision
    th = [0.3, 0.5, 0.7]
    counts = np.array([[50, 200, 0, 0], [40, 100, 10, 0], [10, 20, 40, 0]])
    op = operating_point_at_min_precision(counts, th, 0.7)
    assert op["reachable"] is False and abs(op["max_precision"] - 1 / 3) < 1e-9
    counts2 = np.array([[50, 200, 0, 0], [40, 10, 10, 0], [10, 1, 40, 0]])
    op2 = operating_point_at_min_precision(counts2, th, 0.7)
    assert op2["reachable"] and op2["threshold"] == 0.5 and abs(op2["recall"] - 0.8) < 1e-9
    assert op2["highest_qualifying_threshold"] == 0.7
    assert abs(op2["recall_at_highest_qualifying_threshold"] - 0.2) < 1e-9


def test_bootstrap_weights_preserve_class_composition():
    from ml.evaluation.metrics import stratified_bootstrap_weights
    g = np.array(["oil"] * 5 + ["no_oil"] * 3 + ["lookalike"] * 2)
    w = stratified_bootstrap_weights(g, n_boot=50, seed=1)
    assert w.shape == (50, 10)
    assert np.all(w[:, :5].sum(1) == 5) and np.all(w[:, 5:8].sum(1) == 3) and np.all(w[:, 8:].sum(1) == 2)
    assert np.array_equal(w, stratified_bootstrap_weights(g, n_boot=50, seed=1))


def test_full_val_summary_families_and_selection_key():
    from ml.evaluation import real_s1_val as rv
    rng = np.random.default_rng(2)
    recs = []
    for i in range(12):
        klass = ["oil", "no_oil", "lookalike"][i % 3]
        gt = np.zeros((64, 64), np.uint8)
        if klass == "oil":
            gt[10:30, 10:30] = 1
        p = (rng.random((64, 64)) * 0.3).astype(np.float32)
        p[gt > 0] = 0.9
        if klass == "lookalike":
            p[40:50, 40:50] = 0.8
        recs.append(rv.scene_record("s%02d" % i, klass, p, gt))
    s = rv.summarize(rv.table_from_records(recs), n_boot=50)
    assert s["n_scenes"] == 12 and s["scenes_by_class"] == {"oil": 4, "no_oil": 4, "lookalike": 4}
    op = s["operating_point_global"]
    assert op["reachable"] and op["recall"] == 1.0 and 0.8 < op["threshold"] <= 0.9
    assert s["at_report_threshold"]["lookalike_pixel_fpr"] == 0.0
    assert s["selection_key"][0] == 1.0
    assert s["bootstrap"]["recall_at_min_precision_ci95"] is not None
    # an unreachable table ranks below any reachable one
    for r in recs:
        if r["klass"] == "lookalike":
            pass
    p_bad = [rv.scene_record("b%02d" % i, "lookalike", np.full((64, 64), 0.95, np.float32),
                             np.zeros((64, 64), np.uint8)) for i in range(4)]
    s2 = rv.summarize(rv.table_from_records(recs + p_bad), n_boot=20)
    assert s2["operating_point_global"]["reachable"] is False
    assert s2["selection_key"] < s["selection_key"]
    json.dumps(s)  # serialisable


# --------------------------------------------------------------------------- #
# GPU safety
# --------------------------------------------------------------------------- #
def test_gpu_safety_config_is_conservative_and_cannot_be_loosened():
    from ml.utils.gpu_safety import load_policy
    p = load_policy()
    assert p.pause_c == 86 and p.resume_c == 80 and p.emergency_stop_c == 90
    assert p.launch_stable_s >= 600 and p.resume_stable_s >= 0
    with pytest.raises(ValueError):
        load_policy(pause_c=95)
    with pytest.raises(ValueError):
        load_policy(emergency_stop_c=97)
    with pytest.raises(ValueError):
        load_policy(pause_c=0)
    assert load_policy(pause_c=80, resume_c=70).pause_c == 80


def test_gpu_safety_watcher_pauses_resumes_and_stops():
    from dataclasses import replace

    from ml.utils.gpu_safety import GpuSafetyWatcher, ThermalEmergency, load_policy
    pol = replace(load_policy(), resume_stable_s=0.0)
    seq = iter([70, pol.pause_c, pol.pause_c - 1, pol.resume_c])
    def _read():
        try:
            return next(seq)
        except StopIteration:
            return pol.resume_c
    w = GpuSafetyWatcher(pol, log=lambda m: None, _reader=_read, _sleep=lambda s: None)
    w.check()            # 70: no pause
    w.check()            # pause_c -> waits until resume_c
    assert w.pauses == 1
    seq2 = iter([pol.pause_c, pol.emergency_stop_c])
    def _read2():
        try:
            return next(seq2)
        except StopIteration:
            return pol.emergency_stop_c
    import ml.utils.gpu_safety as _gs

    latch_tmp = ROOT / "artifacts" / "ml_v2" / "_test_latch.json"
    latch_tmp.parent.mkdir(parents=True, exist_ok=True)
    old_latch = _gs.LATCH_PATH
    _gs.LATCH_PATH = latch_tmp
    try:
        w2 = GpuSafetyWatcher(pol, log=lambda m: None, _reader=_read2, _sleep=lambda s: None)
        with pytest.raises(ThermalEmergency):
            w2.check()
    finally:
        _gs.LATCH_PATH = old_latch
        latch_tmp.unlink(missing_ok=True)
    seq3 = iter([None, None, pol.resume_c])
    def _read3():
        try:
            return next(seq3)
        except StopIteration:
            return pol.resume_c
    w3 = GpuSafetyWatcher(
        replace(pol, resume_stable_s=0.0),
        log=lambda m: None,
        _reader=_read3,
        _sleep=lambda s: None,
    )
    w3.check()
    assert w3.pauses == 1


def test_measurement_scripts_inherit_safety_config():
    for rel in ("scripts/real_s1_round1_analysis.py", "scripts/real_s1_eval_checkpoint.py",
                "scripts/real_s1_train.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "load_policy" in src and "GpuSafetyWatcher" in src, rel
    ps1 = (ROOT / "scripts" / "run_real_s1_supervised.ps1").read_text(encoding="utf-8")
    assert "--thermal-pause-c" not in ps1 or "gpu_safety.yaml" in ps1


# --------------------------------------------------------------------------- #
# A2 sampler + dark-window index
# --------------------------------------------------------------------------- #
def _toy_dataset(**kw):
    from ml.data.real.dataset import RealS1Dataset
    ds = RealS1Dataset([], ["TRAIN"], augment=True, crops_per_image=6, seed=11, cache_max=99, **kw)
    rng = np.random.default_rng(0)
    for sid, klass in (("o1", "oil"), ("l1", "lookalike"), ("n1", "no_oil"), ("l2", "lookalike")):
        img = rng.normal(-20, 1, (512, 512, 2)).astype(np.float32)
        mask = np.zeros((512, 512), np.uint8)
        if klass == "oil":
            mask[100:140, 300:360] = 1
        ds.items.append({"sample_id": sid, "klass": klass, "split": "TRAIN", "img": None,
                         "mask": None, "cached": False, "pos_origins": []})
        ds._cache[sid] = (img, mask)
    return ds


def _reference_getitem(ds, index):
    """Verbatim copy of the pre-A2 RealS1Dataset.__getitem__ crop logic."""
    item = ds.items[index % len(ds.items)]
    img, mask = ds._get_pair(item)
    ds._ensure_positive_origins(item, mask)
    h, w = img.shape[:2]
    y, x = 0, 0
    if h > ds.tile or w > ds.tile:
        if (ds.positive_fraction > 0.0 and item["pos_origins"]
                and ds.rng.rand() < ds.positive_fraction):
            y, x = item["pos_origins"][int(ds.rng.randint(len(item["pos_origins"])))]
        else:
            y = int(ds.rng.randint(0, max(1, h - ds.tile + 1)))
            x = int(ds.rng.randint(0, max(1, w - ds.tile + 1)))
    t_img, t_mask = img[y:y + ds.tile, x:x + ds.tile], mask[y:y + ds.tile, x:x + ds.tile]
    t_img, t_mask = ds._augment(t_img, t_mask)
    return ds._to_tensors(t_img, t_mask, item)


def test_a2_fraction_zero_is_rng_identical_to_original_sampler():
    ref = _toy_dataset(positive_fraction=0.5)
    new = _toy_dataset(positive_fraction=0.5, hard_negative_fraction=0.0,
                       hard_negative_origins={"l1": [(0, 0)], "l2": [(128, 128)]})
    for i in range(len(ref)):
        a, b = _reference_getitem(ref, i), new[i]
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        assert b[2]["draw"] in ("positive_window", "uniform")


def test_a2_hard_negative_draws_only_on_indexed_lookalikes():
    origins = {"l1": [(0, 0), (256, 128)], "l2": [(128, 256)]}
    ds = _toy_dataset(positive_fraction=0.5, hard_negative_fraction=1.0, hard_negative_origins=origins)
    seen = {}
    for i in range(len(ds)):
        _, m, meta = ds[i]
        seen.setdefault((meta["klass"], meta["draw"]), 0)
        seen[(meta["klass"], meta["draw"])] += 1
        if meta["klass"] == "lookalike":
            assert meta["draw"] == "hard_negative" and m.sum() == 0
        else:
            assert meta["draw"] != "hard_negative"
    assert seen[("lookalike", "hard_negative")] == 12


def test_dark_window_detector_finds_dark_patch_only():
    from ml.data.real import hard_negatives as hn
    rng = np.random.default_rng(1)
    img = rng.normal(-18, 0.7, (1024, 1024, 2)).astype(np.float32)
    img[600:760, 600:800, hn.DEFAULT_PARAMS["channel"]] -= 8.0  # oil-like dark patch
    img[0:100, 0:100, 1 - hn.DEFAULT_PARAMS["channel"]] -= 8.0  # other channel: must be ignored
    wins = hn.dark_windows(img)
    assert wins, "dark patch not detected"
    for y, x in wins:  # every flagged window overlaps the patch
        assert y < 760 and y + 256 > 600 and x < 800 and x + 256 > 600
    assert (0, 0) not in wins


def test_hard_negative_index_integrity_is_enforced():
    from ml.data.real import hard_negatives as hn
    idx = {"detector": dict(hn.DEFAULT_PARAMS), "split_sha256": "abc", "built_from_split": "TRAIN",
           "windows": {"l1": [[0, 0]], "l2": []}}
    split_map = {"l1": "TRAIN", "l2": "TRAIN", "v1": "VAL"}
    klass = {"l1": "lookalike", "l2": "lookalike", "v1": "lookalike", "o1": "oil"}
    assert hn.validate_index(idx, split_map, klass, "abc") == {"l1": [(0, 0)]}
    with pytest.raises(ValueError):
        hn.validate_index(idx, split_map, klass, "OTHER")
    bad = json.loads(json.dumps(idx))
    bad["windows"]["v1"] = [[0, 0]]
    with pytest.raises(ValueError):
        hn.validate_index(bad, split_map, klass, "abc")
    bad2 = json.loads(json.dumps(idx))
    bad2["windows"]["o1"] = [[0, 0]]
    split_map["o1"] = "TRAIN"
    with pytest.raises(ValueError):
        hn.validate_index(bad2, split_map, klass, "abc")
    with pytest.raises(ValueError):
        hn.validate_index(idx, split_map, klass, "abc", size_by_id={"l1": (200, 200)})


# --------------------------------------------------------------------------- #
# A2 pilot length: 12 epochs on the baseline's 30-epoch LR schedule
# --------------------------------------------------------------------------- #
def test_stop_after_epoch_keeps_baseline_lr_schedule(rst):
    assert rst.last_epoch_to_run(30, None) == 30
    assert rst.last_epoch_to_run(30, 12) == 12
    with pytest.raises(ValueError):
        rst.last_epoch_to_run(30, 31)
    # Same construction as train_experiment: AdamW lr 1e-3, cosine T_max=30.
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    lrs = []
    for _ in range(rst.last_epoch_to_run(30, 12)):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    # history.csv "lr" column of full_20261105_slow_seed42, epochs 1-12
    baseline = [0.0009972609476841367, 0.0009890738003669028, 0.0009755282581475768,
                0.0009567727288213003, 0.0009330127018922195, 0.0009045084971874739,
                0.0008715724127386972, 0.0008345653031794292, 0.0007938926261462366,
                0.00075, 0.0007033683215379003, 0.0006545084971874739]
    assert lrs == pytest.approx(baseline, rel=1e-12, abs=0)
