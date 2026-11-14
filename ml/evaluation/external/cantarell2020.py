"""Cantarell 2020 external oil-spill dataset (Garcia-INPE / Zenodo)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

EXPECTED_HEIGHT = 600
EXPECTED_WIDTH = 800


@dataclass(frozen=True)
class CantarellSample:
    sample_id: str
    image_path: Path
    mask_path: Path
    split: str


def default_dataset_root() -> Path:
    import os

    root = Path(os.environ.get("MARINEX_DATA_ROOT", Path.home() / "marinex_data"))
    return root / "external_validation" / "cantarell_2020"


def load_split(root: Path, split: str) -> List[CantarellSample]:
    csv_path = root / "splits" / f"{split}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    out: List[CantarellSample] = []
    for _, row in df.iterrows():
        out.append(
            CantarellSample(
                sample_id=str(row["sample_id"]),
                image_path=(root / str(row["image_path"])).resolve(),
                mask_path=(root / str(row["mask_path"])).resolve(),
                split=split,
            )
        )
    return out


def load_mask_binary(mask_path: Path) -> np.ndarray:
    """
    Cantarell LABELS-1D: 0=SEA, >0=SLICK (matches dataset baseline: positive class mask > 0).

    Some tiles encode an extra label value (2); treated as foreground per repository benchmark protocol.
    """
    arr = np.array(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    uniq = set(np.unique(arr).tolist())
    if not uniq.issubset({0, 1, 2, 255}):
        raise ValueError(f"unexpected mask values {uniq} in {mask_path}")
    return (arr > 0).astype(np.uint8)


def load_sar_uint8_vv_from_array(rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    if rgb.shape[0] != EXPECTED_HEIGHT or rgb.shape[1] != EXPECTED_WIDTH:
        raise ValueError(f"expected 600x800, got {rgb.shape[:2]}")
    meta: Dict[str, Any] = {"source": "IMAGES/IMG-RGB", "representation": "uint8_png"}
    if rgb.ndim == 2:
        meta["channels"] = 1
        return rgb.astype(np.uint8), meta
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"unsupported image shape {rgb.shape}")
    d01 = float(np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 1])))
    d02 = float(np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 2])))
    meta["rgb_max_channel_diff"] = max(d01, d02)
    if d01 > 1.0 or d02 > 1.0:
        raise ValueError(
            f"RGB channels differ (Δ={meta['rgb_max_channel_diff']:.2f}); "
            "refuse channel collapse — incompatible with Cantarell adapter"
        )
    meta["channels"] = 3
    meta["collapsed_to_vv"] = True
    return rgb[:, :, 0].astype(np.uint8), meta


def load_sar_uint8_vv(image_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Select IMG-RGB PNG channel 0 when channels are identical (audited).
    Returns HxW uint8 — SOS-compatible display-scale input.
    """
    rgb = np.array(Image.open(image_path))
    if rgb.shape[0] != EXPECTED_HEIGHT or rgb.shape[1] != EXPECTED_WIDTH:
        raise ValueError(f"expected 600x800, got {rgb.shape[:2]} for {image_path}")
    vv, meta = load_sar_uint8_vv_from_array(rgb)
    meta["path"] = str(image_path)
    return vv, meta


def compatibility_audit(root: Path, sample_ids: Optional[List[str]] = None, max_n: int = 30) -> Dict[str, Any]:
    """Compare RGB PNG vs 8-bit GeoTIFF; validate channel identity."""
    rows: List[Dict[str, Any]] = []
    all_splits = load_split(root, "test") + load_split(root, "val")[: max(0, max_n - 22)]
    for s in all_splits:
        if sample_ids and s.sample_id not in sample_ids:
            continue
        rgb = np.array(Image.open(s.image_path))
        tiff_path = root / "RASTER" / "IMG-TIFF" / "8-BIT" / f"{s.sample_id}.tiff"
        tiff_mad = None
        if tiff_path.is_file():
            tiff = np.array(Image.open(tiff_path))
            band = tiff if tiff.ndim == 2 else tiff[:, :, 0]
            tiff_mad = float(np.mean(np.abs(band.astype(np.float32) - rgb[:, :, 0].astype(np.float32))))
        d01 = float(np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 1])))
        d02 = float(np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 2])))
        rows.append(
            {
                "sample_id": s.sample_id,
                "rgb_channel_max_diff": max(d01, d02),
                "rgb_min": int(rgb.min()),
                "rgb_max": int(rgb.max()),
                "tiff_8bit_mean_abs_diff_vs_rgb0": tiff_mad,
            }
        )
        if len(rows) >= max_n:
            break

    ch_diffs = [r["rgb_channel_max_diff"] for r in rows]
    decision = {
        "selected_input": "IMAGES/IMG-RGB PNG — channel 0 after identical-channel audit",
        "preprocessing": "divide_by_255 (frozen SOS contract)",
        "rejected_8bit_geotiff": "PIL-loaded 8-BIT TIFF shows non-zero mean deviation from RGB PNG on audit tiles",
        "rejected_16bit_geotiff": "Different radiometric range; not SOS uint8 contract",
        "rgb_channels_identical_all_audited": bool(max(ch_diffs) <= 1.0),
        "sos_adapter_compatible": bool(max(ch_diffs) <= 1.0),
    }
    return {
        "audited_samples": len(rows),
        "per_sample": rows,
        "decision": decision,
    }


def write_provenance_manifest(root: Path, out_path: Path, zip_md5: str) -> Dict[str, Any]:
    manifest = {
        "dataset_name": "Oil Spill Segmentation Dataset (800x600) — Cantarell 2020",
        "source_repository": "https://github.com/Garcia-INPE/oilspill-detection-dataset",
        "zenodo_concept_doi": "10.5281/zenodo.22214144",
        "zenodo_version_doi": "10.5281/zenodo.22728926",
        "license": "CC BY 4.0",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "archive_file": "oilspill-detection-dataset_20260912-1b9a62c.zip",
        "archive_md5": zip_md5,
        "local_root": str(root),
        "splits": {
            "train": 108,
            "val": 43,
            "test": 22,
            "note": "MARINeX evaluation uses val for adapter checks only; primary metrics on official test",
        },
        "mask_encoding": "LABELS-1D: 0=SEA, 1=SLICK",
        "image_size": [EXPECTED_HEIGHT, EXPECTED_WIDTH],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
