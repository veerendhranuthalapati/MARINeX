"""VAL/TRAIN-only REAL_S1 cache access. TEST and Part III are never opened."""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterator

import numpy as np

from ml.data.real.dataset import load_npz_member, normalize_raster

ALLOWED_SPLITS = ("TRAIN", "VAL")
FORBIDDEN_TOKENS = ("test", "locked", "partiii", "13761290", "final")
CLASS_TO_ID = {"oil": 0, "lookalike": 1, "no_oil": 2}
# Classifier labels used by OilLookalikeClassifier pilots.
SCENE_LABELS = {"no_oil": 0, "oil": 1, "lookalike": 2}


def data_root() -> Path:
    return Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data")


def cache_paths() -> tuple[Path, Path]:
    root = data_root()
    return root / "processed/sentinel1/cache_index.csv", root / "processed/sentinel1/cache"


def _refuse_name(sample_id: str) -> None:
    lowered = sample_id.lower()
    if any(tok in lowered for tok in FORBIDDEN_TOKENS):
        raise RuntimeError(f"refusing forbidden sample id {sample_id}")


def iter_split(split: str) -> Iterator[dict]:
    split = split.upper()
    if split not in ALLOWED_SPLITS:
        raise RuntimeError(f"split {split} is locked; only TRAIN and VAL may be read")
    index, cache = cache_paths()
    rows = []
    with index.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["dataset_split"] != split:
                continue
            sample_id = row["sample_id"]
            _refuse_name(sample_id)
            if Path(sample_id).name != sample_id:
                raise RuntimeError(f"invalid sample id {sample_id}")
            path = (cache / f"{sample_id}.npz").resolve()
            if not path.is_relative_to(cache.resolve()) or not path.is_file():
                raise RuntimeError(f"missing cache file for {sample_id}")
            rows.append(
                {
                    "sample_id": sample_id,
                    "klass": row["class"],
                    "path": path,
                    "positive_pixels": int(row["positive_pixels"]),
                }
            )
    expected = 1798 if split == "TRAIN" else 386
    if len(rows) != expected:
        raise RuntimeError(f"{split} expected {expected} rows, got {len(rows)}")
    rows.sort(key=lambda r: r["sample_id"])
    yield from rows


def load_scene(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = load_npz_member(path, "img.npy", dtype=np.float32)
    mask = load_npz_member(path, "mask.npy")
    if img.shape != (2048, 2048, 2) or mask.shape != (2048, 2048):
        raise ValueError(f"unexpected cache shapes {img.shape} {mask.shape}")
    if not np.isfinite(img).all():
        raise FloatingPointError(f"nonfinite image {path.name}")
    return normalize_raster(img), mask.astype(np.uint8, copy=False)
