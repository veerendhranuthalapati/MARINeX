"""Opt-in scene-median normalization. Default path stays unchanged."""
from __future__ import annotations

import numpy as np
import torch

from ml.data.real.dataset import RealS1Dataset, normalize_raster
from ml.data.real.scene_norm import normalize_scene, scene_channel_medians
from ml.evaluation.real_s1_val import threshold_confusion_counts


def _scene(seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    img = rng.uniform(-28.0, -8.0, size=(64, 64, 2)).astype(np.float32)
    img[8:20, 8:20, 1] -= 6.0
    return img


def test_flag_off_batch_matches_clip_only_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "1")
    from ml.data.real import manifest_build

    img = _scene(1)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:14, 10:14] = 1
    path = tmp_path / "s.npz"
    np.savez_compressed(path, img=img, mask=mask)
    row = manifest_build.ManifestRow(
        sample_id="s", klass="oil", source_record="r", source_doi="d",
        archive="a", archive_member="s", member_index=0,
        dataset_split="train", parent_scene_id="s", downloaded=True,
        image_abs_path=str(path), positive_pixels=16, width=64, height=64)
    split_map = {"s": "TRAIN"}
    common = dict(rows=[row], splits=["TRAIN"], tile=32, split_map=split_map,
                  augment=False, crops_per_image=1, seed=42, positive_fraction=0.5)
    base = RealS1Dataset(**common)
    flagged_off = RealS1Dataset(**common, scene_norm="")
    raw, raw_mask = base._get_pair(base.items[0])
    rng = np.random.RandomState(42)
    origins = base._positive_origins(raw_mask, tile=32)
    if origins and rng.rand() < 0.5:
        y, x = origins[int(rng.randint(len(origins)))]
    else:
        y = int(rng.randint(0, 64 - 32 + 1))
        x = int(rng.randint(0, 64 - 32 + 1))
    expected = torch.from_numpy(
        normalize_raster(raw[y:y + 32, x:x + 32])
    ).permute(2, 0, 1).float().contiguous()
    a = base[0]
    b = flagged_off[0]
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[0], expected)


def test_shift_by_7db_gives_same_normalized_crop():
    img = _scene(2)
    refs = (-18.0, -16.0)
    base, _, _ = normalize_scene(img, refs)
    shifted, _, _ = normalize_scene(img + np.float32(7.0), refs)
    assert np.allclose(base, shifted, atol=1e-3, rtol=0)
    assert np.allclose(base.astype(np.float16), shifted.astype(np.float16), atol=1e-3, rtol=0)


def test_zero_fill_block_becomes_reference():
    img = _scene(3)
    img[0:12, :, :] = 0.0
    refs = (-18.5, -15.25)
    out, _, _ = normalize_scene(img, refs)
    block = out[0:12]
    assert np.allclose(block[:, :, 0], refs[0])
    assert np.allclose(block[:, :, 1], refs[1])
    assert block.min() >= refs[0] - 40.0 or block.min() >= min(refs) - 40.0
    assert block.max() <= 10.0
    assert np.all(block >= (min(refs) - 40.0))
    assert np.all(block <= 10.0)


def test_evaluation_counts_use_original_mask_and_grid():
    img = _scene(4)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[16:24, 16:24] = 1
    refs = scene_channel_medians(img)
    normed, _, _ = normalize_scene(img, refs)
    assert normed.shape == img.shape
    assert mask.shape == img.shape[:2]
    probs = np.zeros(mask.shape, dtype=np.float32)
    probs[mask > 0] = 0.9
    counts = threshold_confusion_counts(mask > 0, probs, (0.5,))
    tp, fp, fn, tn = [float(x) for x in counts[0]]
    assert tp == 64
    assert fn == 0
    assert fp == 0
    assert tn == mask.size - 64
    # The normalized image is not the mask, and counts ignore image values.
    assert not np.array_equal(normed[:, :, 0], mask)


def test_cached_medians_match_recomputed_synthetic_and_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "1")
    from ml.data.real import manifest_build
    from ml.data.real.dataset import RealS1Dataset, SceneGroupedSampler
    from ml.data.real.scene_norm import invalid_fraction

    img = _scene(5)
    img[0:4, 0:4, :] = 0.0
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:24, 20:24] = 1
    path = tmp_path / "s5.npz"
    np.savez_compressed(path, img=img, mask=mask)
    m0, m1 = scene_channel_medians(img)
    inv = invalid_fraction(img)
    cache = {"s5": {"scene_median_ch0": m0, "scene_median_ch1": m1, "invalid_fraction": inv}}

    row = manifest_build.ManifestRow(
        sample_id="s5", klass="oil", source_record="r", source_doi="d",
        archive="a", archive_member="s5", member_index=0,
        dataset_split="train", parent_scene_id="s5", downloaded=True,
        image_abs_path=str(path), positive_pixels=16, width=64, height=64)
    common = dict(rows=[row], splits=["TRAIN"], tile=32, split_map={"s5": "TRAIN"},
                  augment=False, crops_per_image=4, seed=42, positive_fraction=0.5,
                  scene_norm="median", scene_norm_ref=(-18.0, -16.0))
    uncached = RealS1Dataset(**common)
    cached = RealS1Dataset(**common, scene_norm_cache=cache)
    for idx in range(4):
        xa, ya, ma = uncached[idx]
        xb, yb, mb = cached[idx]
        assert torch.equal(xa, xb)
        assert torch.equal(ya, yb)
        assert mb["scene_median_ch0"] == m0
        assert mb["scene_median_ch1"] == m1
        assert mb["invalid_fraction"] == inv

    # SceneGroupedSampler block-shuffle (K=8) pools & shuffles crops while loading once.
    calls = []
    orig_load = cached._load
    def counting_load(item):
        calls.append(item["sample_id"])
        return orig_load(item)
    cached._load = counting_load
    cached._cache.clear()
    indices = list(SceneGroupedSampler(cached, seed=42, block_size=8))
    assert len(indices) == 4
    for idx in indices:
        _ = cached[idx]
    assert len(calls) == 1


def test_block_shuffle_pools_k8_scenes_and_loads_once_each(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "1")
    from ml.data.real import manifest_build
    from ml.data.real.dataset import RealS1Dataset, SceneGroupedSampler

    rows = []
    split_map = {}
    for k in range(10):
        img = _scene(k)
        mask = np.zeros((64, 64), dtype=np.uint8)
        if k < 5:
            mask[10:18, 10:18] = 1
        p = tmp_path / f"s{k}.npz"
        np.savez_compressed(p, img=img, mask=mask)
        sid = f"s{k}"
        rows.append(manifest_build.ManifestRow(
            sample_id=sid, klass="oil" if k < 5 else "lookalike",
            source_record="r", source_doi="d", archive="a", archive_member=sid,
            member_index=k, dataset_split="train", parent_scene_id=sid,
            downloaded=True, image_abs_path=str(p),
            positive_pixels=64 if k < 5 else 0, width=64, height=64))
        split_map[sid] = "TRAIN"

    ds = RealS1Dataset(rows=rows, splits=["TRAIN"], tile=32, split_map=split_map,
                       augment=False, crops_per_image=4, seed=42,
                       positive_fraction=0.5, cache_max=16)
    calls = []
    orig = ds._load
    ds._load = lambda it: (calls.append(it["sample_id"]), orig(it))[1]
    idxs = list(SceneGroupedSampler(ds, seed=42, block_size=8))
    assert len(idxs) == 40
    # First block of 8 scenes -> 32 crops, exactly 8 unique scenes
    first_block = [ds.items[i % len(ds.items)]["sample_id"] for i in idxs[:32]]
    assert len(set(first_block)) == 8
    # Verify crops are shuffled (not strictly 4-in-a-row per scene)
    assert any(first_block[j] != first_block[j + 1] for j in range(0, 32, 2))
    for i in idxs:
        _ = ds[i]
    assert len(calls) == 10


def test_real_npz_median_cache_matches_recomputed():
    import os
    from pathlib import Path
    import pytest
    from ml.data.real.dataset import load_npz_member
    from ml.data.real.scene_norm import invalid_fraction, load_median_cache

    cache_json = Path("reports/restart_plan_2026-12/scene_norm_medians_train_val.json")
    if not cache_json.exists():
        pytest.skip("scene_norm_medians_train_val.json not built yet")
    data_root = Path(os.environ.get("MARINEX_DATA_ROOT") or (Path.home() / "marinex_data"))
    npz_dir = data_root / "processed" / "sentinel1" / "cache"
    cache = load_median_cache(cache_json)
    assert len(cache) == 2183
    sample_ids = sorted(cache.keys())
    picks = [sample_ids[0], sample_ids[len(sample_ids) // 3], sample_ids[2 * len(sample_ids) // 3], sample_ids[-1]]
    for sid in picks:
        img = load_npz_member(npz_dir / (sid + ".npz"), "img.npy", dtype=np.float32)
        m0, m1 = scene_channel_medians(img)
        inv = invalid_fraction(img)
        assert cache[sid]["scene_median_ch0"] == m0
        assert cache[sid]["scene_median_ch1"] == m1
        assert cache[sid]["invalid_fraction"] == inv
