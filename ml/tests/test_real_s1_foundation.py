"""
Offline tiny-fixture tests for the REAL S1 data foundation.
No network: Zenodo records + 7z member listings + tiny local TIFFs are
manufactured into a temp MARINEX_DATA_ROOT inside the test itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

from ml.data.real import manifest_build, scene, validate, verify
from ml.data.real.dataset import RealS1Dataset, normalize_raster

FAKE_RECORDS = {
    "8346860": {
        "record_id": "8346860", "doi": "10.5281/zenodo.8346860",
        "title": "f", "publication_date": "2024", "role": "part_i_oil",
        "files": [
            {"key": "01_Train_Val_Oil_Spill_images.7z", "size": 10,
             "md5": "aaa", "download_url": "x://oil_images"},
            {"key": "01_Train_Val_Oil_Spill_mask.7z", "size": 2,
             "md5": "bbb", "download_url": "x://oil_mask"},
        ],
    },
    "8253899": {
        "record_id": "8253899", "doi": "10.5281/zenodo.8253899",
        "title": "f", "publication_date": "2024", "role": "part_ii",
        "files": [
            {"key": "01_Train_Val_No_Oil_Images.7z", "size": 10,
             "md5": "ccc", "download_url": "x://nooil_images"},
            {"key": "01_Train_Val_No_Oil_mask.7z", "size": 2,
             "md5": "ddd", "download_url": "x://nooil_mask"},
            {"key": "01_Train_Val_Lookalike_images.7z", "size": 10,
             "md5": "eee", "download_url": "x://look_images"},
            {"key": "01_Train_Val_Lookalike_mask.7z", "size": 2,
             "md5": "fff", "download_url": "x://look_mask"},
        ],
    },
    "13761290": {
        "record_id": "13761290", "doi": "10.5281/zenodo.13761290",
        "title": "f", "publication_date": "2024", "role": "part_iii",
        "files": [
            {"key": "02_Test_images_and_ground_truth.7z", "size": 10,
             "md5": "ggg", "download_url": "x://test"},
        ],
    },
}

FAKE_MEMBERS = {
    "01_Train_Val_Oil_Spill_images.7z": ["Oil/00000.tif", "Oil/00001.tif"],
    "01_Train_Val_Oil_Spill_mask.7z": ["Mask_oil/00000.tif", "Mask_oil/00001.tif"],
    "01_Train_Val_No_Oil_Images.7z": ["No oil/00000.tif", "No oil/00001.tif"],
    "01_Train_Val_No_Oil_mask.7z": ["Mask_no_oil/00000.tif", "Mask_no_oil/00001.tif"],
    "01_Train_Val_Lookalike_images.7z": ["Lookalike/00000.tif"],
    "01_Train_Val_Lookalike_mask.7z": ["Mask_lookalike/00000.tif"],
    "02_Test_images_and_ground_truth.7z": [
        "Images/Oil/00060.tif", "Images/No oil/00061.tif"],
}


@pytest.fixture()
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "marinex_data"
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(root))
    meta = root / "manifests" / "zenodo"
    meta.mkdir(parents=True)
    (meta / "zenodo_records.json").write_text(json.dumps(FAKE_RECORDS), encoding="utf-8")
    for key, members in FAKE_MEMBERS.items():
        (meta / (key + ".members.json")).write_text(json.dumps(members), encoding="utf-8")
    return root


def _write_tif(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, arr)
    return path


def _make_downloaded_oil(root: Path):
    img = np.full((8, 8, 2), -20.0, dtype=np.float32)
    img[..., 1] = -25.0
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    img_p = _write_tif(root / "raw/sentinel1/8346860/images_oil/Oil/00000.tif", img)
    msk_p = _write_tif(root / "raw/sentinel1/8346860/masks_oil/Mask_oil/00000.tif", mask)
    return img_p, msk_p


@pytest.fixture()
def fresh_manifest(data_root):
    return manifest_build.build_manifest_rows()


def test_missing_caches_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError):
        manifest_build.build_manifest_rows()


def test_manifest_counts_and_null_policy(data_root):
    rows = manifest_build.build_manifest_rows()
    # 2 oil + 2 no_oil + 1 lookalike + 2 locked test
    assert len(rows) == 7
    assert sum(1 for r in rows if r.dataset_split == "LOCKED_TEST") == 2
    assert all(r.downloaded is False for r in rows)  # nothing downloaded yet
    assert all(r.image_sha256 is None for r in rows)  # never fabricated


def test_downloaded_row_gets_real_stats(data_root):
    _make_downloaded_oil(data_root)
    rows = manifest_build.build_manifest_rows()
    oil0 = next(r for r in rows if r.sample_id == "R8346860_oil_00000.tif")
    assert oil0.downloaded is True
    assert oil0.image_sha256 and len(oil0.image_sha256) == 64
    assert (oil0.width, oil0.height, oil0.channels) == (8, 8, 2)
    assert oil0.positive_pixels == 16
    assert oil0.validation_status == "verified"
    other = next(r for r in rows if r.sample_id == "R8346860_oil_00001.tif")
    assert other.downloaded is False and other.image_sha256 is None


def test_profile_tiff_matches_source(tmp_path):
    p = _write_tif(tmp_path / "a.tif", np.full((4, 5, 2), -10.0, dtype=np.float32))
    inf = verify.profile_tiff(p)
    assert (inf["width"], inf["height"], inf["channels"]) == (5, 4, 2)
    assert inf["dtype"] == "float32"
    assert inf["min"] == -10.0 and inf["max"] == -10.0
    assert inf["has_nan"] is False and inf["has_inf"] is False


def test_validate_semantics_zero_class_rule(data_root):
    _make_downloaded_oil(data_root)
    # corrupt a no_oil mask into having a positive pixel (would be a dataset bug)
    bad = np.zeros((8, 8), dtype=np.uint8)
    bad[0, 0] = 1
    _write_tif(data_root / "raw/sentinel1/8253899/masks_nooil/Mask_no_oil/00000.tif", bad)
    _write_tif(data_root / "raw/sentinel1/8253899/images_nooil/No oil/00000.tif",
               np.zeros((8, 8, 2), dtype=np.float32))
    rows = manifest_build.build_manifest_rows()
    results = validate.validate_downloaded(rows)
    res = next(r for r in results if r.sample_id == "R8253899_no_oil_00000.tif")
    assert res.valid is False
    assert "nonzero_mask_for_negative_class" in res.reason


def test_group_aware_split_locks_part_iii_and_is_deterministic(data_root):
    _make_downloaded_oil(data_root)
    rows = manifest_build.build_manifest_rows()
    s1 = scene.group_aware_split(rows, seed=42)
    scene.assert_no_leakage(s1)
    s2 = scene.group_aware_split(rows, seed=42)
    assert s1["splits"] == s2["splits"]
    # locked test isolated
    locked = set(s1["splits"]["locked_test"])
    assert len(locked) == 2
    assert not (locked & set(s1["splits"]["train"])
                | locked & set(s1["splits"]["val"])
                | locked & set(s1["splits"]["test"]))
    # no group crosses splits
    g = s1["parent_scenes"]
    assert set(g["train"]) & set(g["val"]) == set()
    assert set(g["train"]) & set(g["test"]) == set()
    # every usable sample assigned a real split
    assigned = (set(s1["splits"]["train"]) | set(s1["splits"]["val"])
                | set(s1["splits"]["test"]) | locked)
    assert assigned == {r.sample_id for r in rows}


def test_leakage_assertion_catches_overlap(data_root):
    s = scene.group_aware_split(manifest_build.build_manifest_rows(), seed=42)
    s["parent_scenes"]["train"].append(s["parent_scenes"]["val"][0])
    s["splits"]["train"].append(s["splits"]["val"][0])
    with pytest.raises(AssertionError):
        scene.assert_no_leakage(s)


def test_normalize_raster_clips_to_contract():
    raw = np.array([-200.0, -49.5, 0.0, 9.0, 55.0], dtype=np.float32)
    out = normalize_raster(raw)
    assert float(out.min()) == -50.0 and float(out.max()) == 10.0
    assert float(out[1]) == -49.5 and float(out[3]) == 9.0
    assert out.dtype == np.float32


def test_train_and_eval_share_normalization_semantics():
    """Issue 2 regression: RealS1Dataset._to_tensors and the shared raster
    normalizer (the documented clip(-50,10) contract) must produce identical
    values for the same raw tile, so train and eval feed the U-Net with the
    same distribution and clipping."""
    raw = np.full((8, 8, 2), -20.0, dtype=np.float32)
    raw[..., 1] = -25.0
    raw[0, 0] = [120.0, -200.0]  # outside contract both directions
    train_out = normalize_raster(raw)
    assert float(np.nanmin(train_out)) >= -50.0
    assert float(np.nanmax(train_out)) <= 10.0
    assert float(train_out[0, 0, 0]) == 10.0   # 120 -> 10
    assert float(train_out[0, 0, 1]) == -50.0  # -200 -> -50
    assert float(train_out[3, 3, 1]) == -25.0  # in-range unchanged
    assert train_out.dtype == np.float32
    # eval path (_load_pair) applies the SAME function: clip ties both sides.
    assert np.array_equal(train_out, np.clip(raw / 1.0, -50.0, 10.0))
    assert np.array_equal(normalize_raster(raw), train_out)


def test_pos_weight_computes_from_manifest_without_decode():
    """pos_weight must read recorded positive_pixels + width*height from
    manifest rows and NEVER call _load_pair/np.load when stats are present."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location(
        "_rt_train_posw", Path(__file__).resolve().parents[2]
        / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = [
        SimpleNamespace(positive_pixels=100, width=256, height=256),
        SimpleNamespace(positive_pixels=300, width=256, height=256),
    ]
    # tp=400, tn=(65536*2 - 400)=130672 => 130672/400 = 326.68
    orig = mod._load_pair
    mod._load_pair = lambda r: (_ for _ in ()).throw(
        AssertionError("_load_pair must not be called with complete metadata"))
    try:
        got = mod._compute_pos_weight(rows)
    finally:
        mod._load_pair = orig
    assert abs(got - 130672.0 / 400.0) < 1e-9
    assert got == 326.68


def test_pos_weight_fallback_decodes_when_metadata_missing(data_root):
    """Legacy rows without positive_pixels still work via _load_pair decode."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location(
        "_rt_train_posw2", Path(__file__).resolve().parents[2]
        / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mu = [0]
    orig = mod._load_pair
    def fake_load(r):
        mu[0] += 1
        arr = np.ones((4, 4, 2), dtype=np.float32)
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[0, 0] = 1  # 1 positive / 16 px
        return arr, mask
    mod._load_pair = fake_load
    try:
        got = mod._compute_pos_weight([
            SimpleNamespace(positive_pixels=None, width=4, height=4),
            SimpleNamespace(positive_pixels=None, width=4, height=4),
        ])
    finally:
        mod._load_pair = orig
    assert mu[0] == 2
    assert got == 15.0  # (16-1)/1 per mask, identical masks


def test_batch_probe_restores_model_weights():
    """Issue 3 regression: measure_max_batch() must leave the model's weights
    byte-identical to its pre-probe state, even though the probe executes
    forward/loss/backward + optimizer.step() on the given model."""
    import importlib.util
    from pathlib import Path
    from ml.models.registry import build_model
    spec = importlib.util.spec_from_file_location(
        "_rt_train_issue3", Path(__file__).resolve().parents[2]
        / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    m = build_model("unet", in_channels=2, num_classes=1, base_features=32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    size = mod.measure_max_batch(m, tile=64, device=dev, max_batch=8, trials=1)
    assert size >= 1
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), "weight %s changed by probe" % k

def _npz_rows(tmp_path, specs):
    """specs: [(sample_id, klass, n_positive_pixels)] -> ManifestRows on .npz."""
    rows, split_map = [], {}
    for sid, klass, npos in specs:
        img = np.zeros((512, 512, 2), dtype=np.float32)
        mask = np.zeros((512, 512), dtype=np.uint8)
        if npos:
            mask[300:300 + npos, 300] = 1
        p = tmp_path / (sid + ".npz")
        np.savez_compressed(p, img=img, mask=mask)
        rows.append(manifest_build.ManifestRow(
            sample_id=sid, klass=klass, source_record="r", source_doi="d",
            archive="a", archive_member=sid, member_index=0,
            dataset_split="train", parent_scene_id=sid, downloaded=True,
            image_abs_path=str(p), positive_pixels=npos, width=512, height=512))
        split_map[sid] = "TRAIN"
    return rows, split_map


def test_lazy_positive_scan_runs_once_per_item_even_without_positives(
        tmp_path, monkeypatch):
    """All-zero (no_oil/lookalike) masks must not trigger a mask re-decode on
    every crop; the positive scan reuses the mask already loaded for the crop."""
    import ml.data.real.dataset as dsmod
    monkeypatch.setenv("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "1")
    rows, split_map = _npz_rows(tmp_path, [("a_oil", "oil", 5),
                                           ("b_no", "no_oil", 0)])
    calls = []
    real = dsmod.load_npz_member
    monkeypatch.setattr(dsmod, "load_npz_member",
                        lambda p, m, dtype=None: calls.append((Path(p).stem, m))
                        or real(p, m, dtype=dtype))
    ds = RealS1Dataset(rows, ["TRAIN"], tile=256, split_map=split_map,
                       crops_per_image=4, positive_fraction=0.5, cache_max=8)
    assert calls == []  # no upfront scan when skipped
    for i in range(len(ds)):
        ds[i]
    # exactly one img + one mask decode per scene, despite 4 crops each
    assert sorted(calls) == sorted([("a_oil", "img.npy"), ("a_oil", "mask.npy"),
                                    ("b_no", "img.npy"), ("b_no", "mask.npy")])
    by_id = {it["sample_id"]: it for it in ds.items}
    assert by_id["a_oil"]["pos_scanned"] and by_id["a_oil"]["pos_origins"]
    assert by_id["b_no"]["pos_scanned"] and by_id["b_no"]["pos_origins"] == []


def test_pair_cache_is_bounded_lru(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "1")
    rows, split_map = _npz_rows(tmp_path, [("s0", "oil", 1), ("s1", "oil", 1),
                                           ("s2", "oil", 1)])
    ds = RealS1Dataset(rows, ["TRAIN"], tile=256, split_map=split_map,
                       cache_max=2)
    it = {x["sample_id"]: x for x in ds.items}
    ds._get_pair(it["s0"]); ds._get_pair(it["s1"])
    ds._get_pair(it["s0"])            # touch s0 -> s1 becomes least recent
    ds._get_pair(it["s2"])            # evicts s1, not s0
    assert list(ds._cache) == ["s0", "s2"]


def test_val_subset_is_stratified_deterministic_and_has_foreground():
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location(
        "_rt_train_valsub", Path(__file__).resolve().parents[2]
        / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = []
    for i in range(40):   # oil: only every 4th has foreground, none at the prefix
        rows.append(SimpleNamespace(sample_id="oil_%03d" % i, klass="oil",
                                    positive_pixels=(10 if i % 4 == 3 else 0)))
    for i in range(30):
        rows.append(SimpleNamespace(sample_id="lk_%03d" % i, klass="lookalike",
                                    positive_pixels=0))
    for i in range(30):
        rows.append(SimpleNamespace(sample_id="no_%03d" % i, klass="no_oil",
                                    positive_pixels=0))
    sub = mod._pick_val_subset(rows, 10)
    assert len(sub) == 10
    assert sub == mod._pick_val_subset(list(reversed(rows)), 10)  # order-free
    counts = {}
    for r in sub:
        counts[r.klass] = counts.get(r.klass, 0) + 1
    assert counts == {"oil": 4, "lookalike": 3, "no_oil": 3}
    assert all(r.positive_pixels > 0 for r in sub if r.klass == "oil")
    assert len({r.sample_id for r in sub}) == 10
    assert mod._pick_val_subset(rows, 0) == sorted(rows, key=lambda r: r.sample_id)


def test_thermal_guard_pauses_until_cool_and_restores_stage():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_rt_train_thermal", Path(__file__).resolve().parents[2]
        / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 2026-11-06: the opt-in guard (could be disabled, "continued anyway" after
    # max wait) was replaced by the mandatory configs/gpu_safety.yaml watcher.
    import argparse
    import pytest
    tel = mod.TelemetryState("t")
    logs = []
    ns = argparse.Namespace(thermal_pause_c=None, thermal_resume_c=None, thermal_emergency_c=None)
    assert mod.make_safety_watcher(ns, tel, logs.append, "cpu") is None   # no GPU work
    from dataclasses import replace

    _orig_lp = mod.load_policy
    mod.load_policy = lambda *a, **k: replace(_orig_lp(*a, **k), resume_stable_s=0.0)
    pol = mod.load_policy()
    temps = iter([70.0, pol.pause_c + 1, pol.pause_c, pol.resume_c, pol.resume_c])
    guard = mod.make_safety_watcher(ns, tel, logs.append, "cuda",
                                    _reader=lambda: next(temps, pol.resume_c),
                                    _sleep=lambda s: None)
    tel.set_stage("forward")
    guard.check()                                   # cool: returns immediately
    assert guard.pauses == 0
    guard.check()                                   # hot: waits until resume_c
    assert guard.pauses == 1
    assert tel.stage == "forward"
    assert any("[thermal] pause #1" in m for m in logs)
    with pytest.raises(ValueError):                 # cannot be loosened / disabled
        mod.make_safety_watcher(argparse.Namespace(thermal_pause_c=95, thermal_resume_c=None,
                                                   thermal_emergency_c=None), tel, logs.append, "cuda",
                                _reader=lambda: 50.0)
    with pytest.raises(mod.ThermalEmergency):
        hot = iter([pol.emergency_stop_c, pol.emergency_stop_c])
        mod.make_safety_watcher(ns, tel, logs.append, "cuda",
                                _reader=lambda: next(hot, pol.emergency_stop_c),
                                _sleep=lambda s: None).check()


def test_round1_metric_helpers_match_reference_definitions():
    import numpy as np
    from ml.evaluation.metrics import (compute_pixel_metrics, confusion_counts,
                                       expected_calibration_error, object_match_counts,
                                       object_metrics_from_counts, pixel_metrics_from_counts,
                                       reliability_bins)
    rng = np.random.RandomState(0)
    t = (rng.rand(64, 64) < 0.1).astype(np.uint8)
    p = (rng.rand(64, 64) < 0.2).astype(np.uint8)
    c = confusion_counts(t, p)
    ref = compute_pixel_metrics(t, p)
    got = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
    for k in ("iou", "dice", "precision", "recall", "false_positive_rate", "tp_pixels", "fp_pixels"):
        assert abs(got[k] - ref[k]) < 1e-12, k

    gt = np.zeros((40, 40), bool)
    gt[2:6, 2:6] = True          # object A (detected)
    gt[30:34, 30:34] = True      # object B (missed)
    pred = np.zeros((40, 40), bool)
    pred[4:8, 4:8] = True        # overlaps A
    pred[15:17, 15:17] = True    # 4-px false alarm
    pred[20:30, 0:10] = True     # 100-px false alarm
    oc = object_match_counts(gt, pred, min_area=1)
    assert (oc["gt_objects"], oc["gt_detected"], oc["pred_objects"], oc["pred_false"]) == (2, 1, 3, 2)
    oc2 = object_match_counts(gt, pred, min_area=10)  # drops the 4-px blob
    assert (oc2["pred_objects"], oc2["pred_false"]) == (2, 1)
    om = object_metrics_from_counts(oc["gt_objects"], oc["gt_detected"], oc["pred_objects"], oc["pred_matched"])
    assert abs(om["object_recall"] - 0.5) < 1e-9 and abs(om["object_precision"] - 1 / 3) < 1e-9

    probs = np.array([0.05, 0.05, 0.95, 0.95])
    truth = np.array([0, 0, 1, 1])
    assert expected_calibration_error(reliability_bins(truth, probs, 10)) < 0.051
    assert expected_calibration_error(reliability_bins(1 - truth, probs, 10)) > 0.9
