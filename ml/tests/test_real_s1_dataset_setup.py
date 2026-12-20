"""Unit tests for REAL_S1 dataset setup guards (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.data.real import dataset_setup as ds
from ml.data.real import open_set_inventory as inv
from ml.data.real.dataset import available_rows


@pytest.fixture()
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "marinex_data"
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(root))
    return root


def test_available_rows_excludes_locked_by_default(data_root, monkeypatch, tmp_path):
    repo = Path(__file__).resolve().parents[2]
    manifest = repo / "data" / "manifests" / "REAL_S1_V1.csv"
    if not manifest.exists():
        pytest.skip("committed manifest required")
    split = repo / "data" / "splits" / "real_s1_v1_split.json"
    cache = data_root / "processed" / "sentinel1" / "cache"
    cache.mkdir(parents=True)
    sid = "R13761290_oil_00060.tif"
    np.savez_compressed(cache / (sid + ".npz"), img=np.zeros((8, 8, 2), dtype=np.float16),
                        mask=np.zeros((8, 8), dtype=np.uint8),
                        member="x", positive_pixels=0, image_sha256="a", mask_sha256="b",
                        val_min=0, val_max=0, val_mean=0)
    idx = data_root / "processed" / "sentinel1" / "cache_index.csv"
    idx.parent.mkdir(parents=True, exist_ok=True)
    idx.write_text(
        "sample_id,class,dataset_split,source_record,archive,archive_member,"
        "image_sha256,mask_sha256,width,height,channels,dtype,val_min,val_max,val_mean,"
        "has_nan,has_inf,positive_pixels,positive_fraction,georeferenced,crs,"
        "image_size_bytes,cache_size_bytes,status,verified_at\n"
        "%s,oil,LOCKED_TEST,13761290,a,m,hs,ms,8,8,2,float32,0,0,0,0,0,0,0,0,,0,0,verified,\n"
        % sid,
        encoding="utf-8",
    )
    # available_rows reads the committed repo manifest path
    rows = available_rows(manifest, cache_dir=cache)
    assert all(r.sample_id != sid for r in rows)
    with pytest.raises(inv.InventoryError):
        available_rows(manifest, cache_dir=cache, strict=True)
    res = inv.resolve_open_set_rows(manifest, split, cache)
    assert sid in res.locked_in_index


def test_quarantine_moves_without_loading_pixels(data_root, monkeypatch):
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(data_root))
    cache = data_root / "processed" / "sentinel1" / "cache"
    cache.mkdir(parents=True)
    sid = "R13761290_lookalike_00061.tif"
    p = cache / (sid + ".npz")
    np.savez_compressed(p, img=np.zeros((4, 4, 2)), mask=np.zeros((4, 4)))
    idx = data_root / "processed/sentinel1/cache_index.csv"
    idx.write_text(
        "sample_id,status\n%s,verified\n" % sid, encoding="utf-8"
    )
    # patch locked ids for isolated test
    monkeypatch.setattr(ds, "locked_sample_ids", lambda: {sid})
    exp = ds.quarantine_locked_test_caches(dry_run=False)
    assert sid in exp["quarantined_sample_ids"]
    assert not p.exists()
    assert (data_root / ds.QUARANTINE_REL / (sid + ".npz")).exists()


def test_manifest_member_mapping_fake(data_root, monkeypatch):
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(data_root))
    meta = data_root / "manifests" / "zenodo"
    meta.mkdir(parents=True)
    key = "01_Train_Val_Oil_Spill_images.7z"
    (meta / (key + ".members.json")).write_text(json.dumps(["Oil/00000.tif"]),
                                                encoding="utf-8")
    records = {"8346860": {"files": [{"key": key, "size": 1, "md5": "x"}]}}
    monkeypatch.setattr(ds, "load_manifest_df", lambda: __import__("pandas").DataFrame([{
        "sample_id": "R8346860_oil_00000.tif",
        "archive": key,
        "archive_member": "Oil/00000.tif",
    }]))
    ok, issues = ds.manifest_member_mapping_check(records)
    assert ok is True
    assert issues == []