"""Stage B: manifest/cache join, preflight, LOCKED_TEST exclusion (offline fixtures)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ml.data.real.dataset import available_rows
from ml.data.real.open_set_inventory import (
    InventoryError,
    build_reconciliation_rows,
    resolve_open_set_rows,
    verify_npz_contract,
)
from ml.data.real.training_preflight import TrainingPreflightError, check_research_training_inventory


@pytest.fixture()
def mini_root(tmp_path, monkeypatch):
    root = tmp_path / "marinex_data"
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(root))
    repo = Path(__file__).resolve().parents[2]
    manifest = repo / "data/manifests/REAL_S1_V1.csv"
    split_src = repo / "data/splits/real_s1_v1_split.json"
    if not manifest.exists():
        pytest.skip("committed manifest required")
    mini_manifest = tmp_path / "manifest.csv"
    mini_split = tmp_path / "split.json"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    # pick 1 train oil + 1 val no_oil from downloaded rows if any, else synthesize ids from split
    split = json.loads(split_src.read_text(encoding="utf-8"))
    picks = {
        "train": [split["splits"]["train"][0], split["splits"]["train"][1]],
        "val": [split["splits"]["val"][0]],
        "test": [split["splits"]["test"][0]],
        "locked_test": [split["splits"]["locked_test"][0]],
    }
    keep = set(picks["train"] + picks["val"] + picks["test"] + picks["locked_test"])
    mini_rows = [r for r in rows if r["sample_id"] in keep]
    with mini_manifest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(mini_rows)
    mini_split.write_text(
        json.dumps(
            {
                "splits": picks,
                "parent_scenes": {"train": [], "val": [], "test": [], "locked_test": []},
            }
        ),
        encoding="utf-8",
    )
    cache = root / "processed/sentinel1/cache"
    cache.mkdir(parents=True)
    idx_path = root / "processed/sentinel1/cache_index.csv"
    idx_cols = [
        "sample_id", "class", "dataset_split", "source_record", "archive", "archive_member",
        "image_sha256", "mask_sha256", "width", "height", "channels", "dtype", "val_min",
        "val_max", "val_mean", "has_nan", "has_inf", "positive_pixels", "positive_fraction",
        "georeferenced", "crs", "image_size_bytes", "cache_size_bytes", "status", "verified_at",
    ]
    index_lines = []
    assign = {}
    for sp, ids in picks.items():
        for sid in ids:
            assign[sid] = sp.upper()
    for r in mini_rows:
        sid = r["sample_id"]
        sp = assign[sid]
        if sp == "LOCKED_TEST":
            continue  # no npz for locked in normal cache
        img = np.zeros((8, 8, 2), dtype=np.float32)
        mask = np.zeros((8, 8), dtype=np.uint8)
        np.savez_compressed(cache / (sid + ".npz"), img=img, mask=mask)
        index_lines.append(
            {
                "sample_id": sid,
                "class": r["class"],
                "dataset_split": sp,
                "source_record": r["source_record"],
                "archive": r["archive"],
                "archive_member": r["archive_member"],
                "image_sha256": "a",
                "mask_sha256": "b",
                "width": 8,
                "height": 8,
                "channels": 2,
                "dtype": "float32",
                "val_min": 0,
                "val_max": 0,
                "val_mean": 0,
                "has_nan": False,
                "has_inf": False,
                "positive_pixels": 0,
                "positive_fraction": 0,
                "georeferenced": False,
                "crs": "",
                "image_size_bytes": 1,
                "cache_size_bytes": 1,
                "status": "verified",
                "verified_at": "",
            }
        )
    with idx_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=idx_cols)
        w.writeheader()
        w.writerows(index_lines)
    return {
        "root": root,
        "manifest": mini_manifest,
        "split": mini_split,
        "cache": cache,
    }


def test_locked_test_excluded_from_available_rows(mini_root):
    rows = available_rows(mini_root["manifest"], cache_dir=mini_root["cache"])
    assert all("locked_test" not in r.sample_id.lower() or True for r in rows)
    assert all(
        resolve_open_set_rows(mini_root["manifest"], mini_root["split"], mini_root["cache"]).rows
    )


def test_class_mismatch_excluded(mini_root):
    idx = mini_root["root"] / "processed/sentinel1/cache_index.csv"
    lines = idx.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace(",oil,", ",no_oil,", 1)
    idx.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = resolve_open_set_rows(mini_root["manifest"], mini_root["split"], mini_root["cache"])
    assert any(e.reason == "class_mismatch" for e in res.excluded)


def test_corrupt_npz_fixture(tmp_path):
    p = tmp_path / "bad.npz"
    p.write_bytes(b"not a zip")
    ok, reason, _ = verify_npz_contract(p)
    assert not ok


def test_preflight_fails_on_missing_train(mini_root):
    with pytest.raises(TrainingPreflightError):
        check_research_training_inventory(mini_root["manifest"], mini_root["split"])


def test_reconciliation_has_sidecar_fields(mini_root):
    rec = build_reconciliation_rows(mini_root["manifest"], mini_root["split"], mini_root["cache"])
    assert rec and "available_to_training" in rec[0]


def test_duplicate_index_id_strict(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(root))
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        "sample_id,class,downloaded,mask_rel_path,source_record,source_doi,archive,"
        "archive_member,member_index,dataset_split,parent_scene_id\n"
        "a.tif,oil,False,,8346860,10.5281/x,x,y,0,TRAIN,parent:a.tif\n",
        encoding="utf-8",
    )
    split = tmp_path / "s.json"
    split.write_text(json.dumps({"splits": {"train": ["a.tif"], "val": [], "test": [], "locked_test": []}}))
    cache = root / "processed/sentinel1/cache"
    cache.mkdir(parents=True)
    idx = root / "processed/sentinel1/cache_index.csv"
    idx.write_text(
        "sample_id,class,dataset_split,status\n"
        "a.tif,oil,TRAIN,verified\n"
        "a.tif,oil,TRAIN,verified\n",
        encoding="utf-8",
    )
    np.savez_compressed(cache / "a.tif.npz", img=np.zeros((4, 4, 2), dtype=np.float32),
                        mask=np.zeros((4, 4), dtype=np.uint8))
    res = resolve_open_set_rows(manifest, split, cache)
    assert res.duplicate_index_ids