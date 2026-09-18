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

from ml.data.real import manifest_build, scene, validate, verify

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