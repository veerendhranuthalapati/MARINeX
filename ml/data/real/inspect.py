"""
Dataset inspection for the REAL S1 dataset.

Produces (from the manifest + whatever is actually downloaded):
  * dataset_summary.json  -- counts per class/split, verification status,
                             dimensions, dtypes, channel spread, positive-ratio
                             statistics, zero-mask stats, duplicates.
  * dataset_summary.csv   -- per-class aggregate rows (machine-readable).
  * sample panels         -- raw VV / VH / mask / overlay PNGs per class for
                             visual QA (downsampled; never claims georeference).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .manifest_build import ManifestRow


def build_summary(rows: List[ManifestRow]) -> Dict[str, Any]:
    total = len(rows)
    n_downloaded = sum(1 for r in rows if r.downloaded)
    n_verified = sum(1 for r in rows if r.validation_status == "verified")

    dims: Counter = Counter()
    dtypes: Counter = Counter()
    classes: Counter = Counter(r.klass for r in rows)
    splits: Counter = Counter(r.dataset_split for r in rows)
    statuses: Counter = Counter(r.validation_status for r in rows)
    zero_masks = 0
    pos_fracs: Dict[str, List[float]] = {}
    per_class_pos = {}

    for r in rows:
        if r.downloaded:
            dims[(r.width, r.height)] += 1
            dtypes[r.dtype] += 1
            if r.positive_fraction is not None:
                pos_fracs.setdefault(r.klass, []).append(r.positive_fraction)
                per_class_pos.setdefault(r.klass, {"positive_images": 0, "zero_images": 0})
                if r.positive_pixels == 0:
                    zero_masks += 1
                    per_class_pos[r.klass]["zero_images"] += 1
                else:
                    per_class_pos[r.klass]["positive_images"] += 1

    pos_stats = {}
    for k, v in pos_fracs.items():
        arr = np.asarray(v, dtype=float)
        pos_stats[k] = {
            "n": int(arr.size),
            "mean_positive_fraction": round(float(arr.mean()), 6),
            "min_positive_fraction": round(float(arr.min()), 6),
            "max_positive_fraction": round(float(arr.max()), 6),
        }

    dup_names = _duplicate_filenames(rows)
    dup_content = _duplicate_content(rows)

    return {
        "dataset": "REAL_S1_V1",
        "total_members": total,
        "downloaded_images": n_downloaded,
        "verified_pairs": n_verified,
        "classes": dict(classes),
        "splits": dict(splits),
        "validation_status": dict(statuses),
        "dimensions": {("%dx%d" % k): v for k, v in sorted(dims.items())},
        "dtypes": dict(dtypes),
        "positive_fraction_stats": pos_stats,
        "per_class_positive_zero_image_counts": per_class_pos,
        "zero_mask_images_total": zero_masks,
        "duplicate_filenames_within_archive": dup_names,
        "duplicate_content_groups": dup_content,
    }


def _duplicate_filenames(rows: List[ManifestRow]) -> List[str]:
    seen: Dict[str, str] = {}
    dups = []
    for r in rows:
        name = Path(r.archive_member).name
        if name in seen:
            dups.append(name)
        else:
            seen[name] = r.archive
    return sorted(set(dups))


def _duplicate_content(rows: List[ManifestRow]) -> List[int]:
    by_hash: Dict[str, List[str]] = {}
    for r in rows:
        if r.image_sha256:
            by_hash.setdefault(r.image_sha256, []).append(r.sample_id)
    return [len(v) for v in by_hash.values() if len(v) > 1]


def write_summary(summary: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "dataset_summary.json"
    jp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = []
    classes = summary["classes"]
    splits = summary["splits"]
    all_classes = sorted(set(classes) | set(summary["per_class_positive_zero_image_counts"]))
    for c in all_classes:
        ps = summary["positive_fraction_stats"].get(c, {})
        rows.append({
            "class": c,
            "members": classes.get(c, 0),
            "positive_fraction_mean": ps.get("mean_positive_fraction", ""),
            "positive_fraction_min": ps.get("min_positive_fraction", ""),
            "positive_fraction_max": ps.get("max_positive_fraction", ""),
        })
    cp = out_dir / "dataset_summary.csv"
    with open(cp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["class", "members",
                                           "positive_fraction_mean",
                                           "positive_fraction_min",
                                           "positive_fraction_max"])
        w.writeheader()
        w.writerows(rows)
    return jp


def make_sample_panels(rows: List[ManifestRow], out_dir: Path,
                       limit_per_class: int = 3) -> Dict[str, int]:
    """Downsampled 2x2 panels (VV, VH, mask, overlay) per downloaded sample."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    picked: Dict[str, List[ManifestRow]] = {}
    for r in rows:
        if r.downloaded and r.image_abs_path and r.mask_rel_path:
            picked.setdefault(r.klass, []).append(r)

    made = 0
    from . import storage
    for klass, items in sorted(picked.items()):
        for r in items[:limit_per_class]:
            arr = read_downsample(Path(r.image_abs_path))
            mask = read_downsample_mask(storage.abspath(r.mask_rel_path))
            fig, axs = plt.subplots(1, 4, figsize=(16, 4))
            axs[0].imshow(arr[..., 0], cmap="gray"); axs[0].set_title("VV (dB, downsample)")
            if arr.shape[-1] > 1:
                axs[1].imshow(arr[..., 1], cmap="gray")
            axs[1].set_title("VH" if arr.shape[-1] > 1 else "VH unavailable")
            axs[2].imshow(mask, cmap="gray", vmin=0, vmax=1); axs[2].set_title("GT mask")
            axs[3].imshow(arr[..., 0], cmap="gray")
            axs[3].imshow(mask, cmap="Reds", alpha=0.5 * (mask > 0))
            axs[3].set_title("overlay")
            for a in axs:
                a.axis("off")
            fig.suptitle("class=%s sample_id=%s" % (klass, r.sample_id))
            fig.savefig(out_dir / ("%s_%s.png" % (klass, r.sample_id)),
                        bbox_inches="tight", dpi=110)
            plt.close(fig)
            made += 1
    return {"panels": made}


def read_downsample(path: Path, max_side: int = 512) -> np.ndarray:
    import tifffile
    from PIL import Image
    with tifffile.TiffFile(str(path)) as tf:
        arr = np.asarray(tf.asarray())
    if arr.ndim == 2:
        arr = arr[..., None]
    h, w = arr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        out = []
        for c in range(arr.shape[-1]):
            im = Image.fromarray(arr[..., c].astype(np.float32))
            out.append(np.asarray(im.resize((int(w * scale), int(h * scale)),
                                            Image.Resampling.BILINEAR), dtype=np.float32))
        arr = np.stack(out, axis=-1)
    return np.asarray(arr, dtype=np.float32)


def read_downsample_mask(path: Path, max_side: int = 512) -> np.ndarray:
    import tifffile
    from PIL import Image
    with tifffile.TiffFile(str(path)) as tf:
        arr = np.asarray(tf.asarray(), dtype=np.float32)
    h, w = arr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        im = Image.fromarray(arr)
        arr = np.asarray(im.resize((int(w * scale), int(h * scale)),
                                   Image.Resampling.NEAREST), dtype=np.float32)
    return (arr > 0).astype(np.float32)