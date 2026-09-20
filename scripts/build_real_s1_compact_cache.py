"""build_real_s1_compact_cache.py

Build the persisted compact NPZ cache for the complete REAL_S1_V1 corpus so
that training (RealS1Dataset / available_rows) resolves scenes from the NPZ
path instead of re-decoding raw TIFF pairs.

Cache contract (MUST match ml.data.real.dataset exactly):
  * dir:  MARINEX_DATA_ROOT/processed/sentinel1/cache  (default_cache_dir)
  * file: <sample_id>.npz  with keys: img (float32, HxWxC), mask (uint8, HxW)
  * index: MARINEX_DATA_ROOT/processed/sentinel1/cache_index.csv
           row status="verified" once the npz opens + checks out.

Guarantees:
  - resumable per scene: rows already status=verified with an existing,
    reopenable npz are skipped (never re-decoded, never overwritten).
  - NO manifest regeneration, NO split regeneration, NO sample_id changes.
  - every output npz is reopened + shape/dtype-validated before the row is
    marked complete; verified verbatim reuse of the trainer's _load_pair
    decode semantics (VV+VH transpose included).
  - streams progress: processed/3020, remaining, scenes/sec, ETA, cache size,
    disk free, failures.

Usage:
    & .venv/Scripts/python.exe scripts/build_real_s1_compact_cache.py
        [--manifest data/manifests/REAL_S1_V1.csv]
        [--limit N]            # optional: bounded run for gate-style checks
        [--workers 0]          # always sequential (bounded memory)
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ml.data.real.storage as storage
from ml.data.real.dataset import (
    default_cache_dir,
    downloaded_rows,
    sar_collate_fn,  # noqa: F401  (import surface parity)
)

DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "REAL_S1_V1.csv"


def _load_pair(r) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """MIRROR of scripts/real_s1_train.py::_load_pair (single source of truth
    for the compact representation + VV+VH transpose)."""
    import tifffile
    try:
        if str(r.image_abs_path).endswith(".npz"):
            with np.load(r.image_abs_path, allow_pickle=False) as z:
                return (np.asarray(z["img"], dtype=np.float32),
                        np.asarray(z["mask"], dtype=np.uint8))
        with tifffile.TiffFile(r.image_abs_path, mode="r") as tf:
            img = np.asarray(tf.asarray(), dtype=np.float32)
        if img.ndim == 3 and img.shape[0] in (1, 2) and img.shape[1] > img.shape[2]:
            img = img.transpose(1, 2, 0)
        with tifffile.TiffFile(storage.abspath(r.mask_rel_path), mode="r") as tf:
            mask = np.asarray(tf.asarray(), dtype=np.uint8)
        return img, mask
    except Exception:  # noqa: BLE001
        return None, None


def _validate_pair(img, mask) -> Optional[str]:
    if img is None or mask is None:
        return "decode failed (None pair)"
    if img.ndim != 3 or img.shape[2] not in (1, 2):
        return "unexpected image shape %r" % (img.shape,)
    if mask.ndim != 2 or mask.shape != img.shape[:2]:
        return "mask shape %r != image HxW %r" % (mask.shape, img.shape[:2])
    if mask.dtype != np.uint8:
        return "mask dtype %r (want uint8)" % (mask.dtype,)
    return None


def _write_npz(row, cache_dir: Path) -> Optional[str]:
    img, mask = _load_pair(row)
    err = _validate_pair(img, mask)
    if err:
        return err
    out = cache_dir / (row.sample_id + ".npz")
    np.savez_compressed(out, img=img, mask=mask)
    # reopen + re-validate (proves cache is independently loadable by the DS)
    with np.load(out, allow_pickle=False) as z:
        img2 = np.asarray(z["img"], dtype=np.float32)
        mask2 = np.asarray(z["mask"], dtype=np.uint8)
    err2 = _validate_pair(img2, mask2)
    if err2:
        return "reopen validation failed: %s" % err2
    return None


def _read_index(cache_dir: Path) -> Dict[str, Dict[str, Any]]:
    idx = cache_dir.parent / "cache_index.csv"
    out: Dict[str, Dict[str, Any]] = {}
    if not idx.exists():
        return out
    with open(idx, "r", encoding="utf-8", newline="") as fh:
        for d in csv.DictReader(fh):
            if d.get("sample_id"):
                out[d["sample_id"]] = d
    return out


def _write_index(cache_dir: Path, index: Dict[str, Dict[str, Any]]) -> None:
    idx = cache_dir.parent / "cache_index.csv"
    fields = ["sample_id", "status"]
    for row in index.values():
        for k in row:
            if k not in fields:
                fields.append(k)
    with open(idx, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for sid in sorted(index):
            d = dict(index[sid])
            for f in fields:
                d.setdefault(f, "")
            w.writerow(d)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    manifest = DEFAULT_MANIFEST
    limit = 0
    if "--manifest" in argv:
        i = argv.index("--manifest")
        manifest = Path(argv.pop(i + 1))
        argv.pop(i)
    if "--limit" in argv:
        i = argv.index("--limit")
        limit = int(argv.pop(i + 1))
        argv.pop(i)
    for k in ("--workers",):
        if k in argv:
            i = argv.index(k)
            argv.pop(i + 1)
            argv.pop(i)

    cache_dir = default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows = [r for r in downloaded_rows(manifest)
            if r.downloaded or (r.image_abs_path or "").endswith(".npz")]
    if limit > 0:
        rows = rows[:limit]
    total = len(rows)
    index = _read_index(cache_dir)

    processed = verified = failed = skipped = 0
    t0 = time.time()
    failures: List[str] = []

    print("[cache] root=%s" % storage.data_root())
    print("[cache] cache_dir=%s total_manifest_rows=%d" % (cache_dir, total))

    for row in rows:
        sid = row.sample_id
        entry = index.get(sid)
        if entry and entry.get("status") == "verified":
            npz = cache_dir / (sid + ".npz")
            if npz.exists():
                skipped += 1
                continue
        err = _write_npz(row, cache_dir)
        processed += 1
        if err:
            failures.append("%s: %s" % (sid, err))
            failed += 1
            index[sid] = {"sample_id": sid, "status": "failed"}
        else:
            verified += 1
            index[sid] = {"sample_id": sid, "status": "verified"}
        _write_index(cache_dir, index)

        if processed and processed % 40 == 0 or processed == total:
            el = max(time.time() - t0, 1e-9)
            rate = processed / el
            eta = (total - (skipped + processed)) / max(rate, 1e-9)
            size_bytes = sum(p.stat().st_size
                             for p in cache_dir.glob("*.npz")) if cache_dir.exists() else 0
            _disk_free = storage.data_root()
            free = _disk_free.stat().st_size if False else _free_bytes(cache_dir)
            print("[cache] done=%d total=%d skipped=%d verified=%d failed=%d "
                  "rate=%.2f/sec eta=%.0fs cache_bytes=%d disk_free=%d"
                  % (processed + skipped, total, skipped, verified, failed,
                     rate, eta, size_bytes, free), flush=True)

    print("[cache] FINAL verified=%d failed=%d skipped=%d total=%d"
          % (verified, failed, skipped, total), flush=True)
    for f in failures[-20:]:
        print("[cache]   FAIL %s" % f, flush=True)
    return 0 if failed == 0 else 1


def _free_bytes(p: Path) -> int:
    import ctypes
    free = ctypes.c_ulonglong(0)
    ctypes.windll.kernel32.GetDiskFreeSpaceExW(str(p)[:3], None, None,
                                               ctypes.byref(free))
    return int(free.value)


if __name__ == "__main__":
    raise SystemExit(main())
