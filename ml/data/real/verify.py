"""
Verification for the REAL S1 dataset (Zenodo Sentinel-1 oil spill).

* verify_archive_md5    : compare a local downloaded archive against the md5
                          published by Zenodo (we never claim integrity we did
                          not measure).
* verify_archive_7z_test: run a 7-Zip `t` style test over a LOCAL archive via
                          py7zr (no 7z binary required). Returns per-archive
                          PASS/FAIL plus any CRC/data errors surfaced.
* profile_tiff / profile_mask: read real 2048x2048x2 float32 Sigma0-dB TIFFs
                          via tifffile (Pillow cannot decode these LZW TIFFs)
                          and real masks; report dims, dtype, channel stats,
                          finiteness, and georeferencing honestly.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def verify_archive_md5(archive: Path, expected_md5: str) -> Dict[str, Any]:
    if not archive.exists():
        return {"status": "missing", "path": str(archive)}
    t0 = time.time()
    got = md5_file(archive)
    return {
        "path": str(archive),
        "size_bytes": archive.stat().st_size,
        "md5_expected": expected_md5,
        "md5_computed": got,
        "match": got == expected_md5,
        "seconds": round(time.time() - t0, 2),
    }


def verify_archive_7z_test(archive: Path, full: bool = True) -> Dict[str, Any]:
    """Inspect/test a LOCAL 7z archive via py7zr.

    full=True  -> ``arc.test()`` full CRC pass (authoritative; for SOLID
                  archives this decompresses the whole block -> minutes).
    full=False -> cheap header parse (``getnames()`` only); catches truncated
                  or garbage archives in seconds even when solid.
    """
    if not archive.exists():
        return {"status": "missing", "path": str(archive)}
    import py7zr
    errors: list = []
    n = 0
    t0 = time.time()
    try:
        with py7zr.SevenZipFile(str(archive)) as arc:
            names = list(arc.getnames())  # header parse only (never decompress)
            n = len(names)
        if full:
            with py7zr.SevenZipFile(str(archive)) as arc:
                arc.test()  # full CRC verification (local file only)
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))
    return {
        "path": str(archive),
        "members": n,
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
        "seconds": round(time.time() - t0, 2),
    }


def profile_tiff(path: Path) -> Dict[str, Any]:
    """Profile a real Sentinel-1 Sigma0-dB 2-channel TIFF (VV, VH)."""
    import numpy as np
    import tifffile
    with tifffile.TiffFile(str(path)) as tf:
        arr = tf.asarray()
        tags = tf.pages[0].tags
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[0] in (1, 2, 3) and arr.shape[1] > arr.shape[0]:
        arr = arr.transpose(1, 2, 0)
    has_nan = bool(np.isnan(arr).any())
    has_inf = bool(np.isinf(arr).any())
    finite = arr[np.isfinite(arr)]
    geotags = ["modelpixel", "geotiepoint", "geoascii"]
    has_geo = any(str(k).casefold() in tags for k in geotags)
    crs = None
    if has_geo:
        try:
            crs = str(tags.get("GeoAsciiParamsTag").value)[:128] if "GeoAsciiParamsTag" in tags else None
        except Exception:  # noqa: BLE001
            crs = None
    ch = 1 if arr.ndim == 2 else int(arr.shape[-1])
    flat = np.asarray(arr).ravel()
    fflat = flat[np.isfinite(flat)]
    ch_stats = []
    if arr.ndim == 3:
        for c in range(arr.shape[-1]):
            band = arr[..., c]
            fb = band[np.isfinite(band)]
            if fb.size:
                ch_stats.append({"channel": c, "min": float(fb.min()),
                                 "max": float(fb.max()), "mean": float(fb.mean())})
    return {
        "path": str(path),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "channels": ch,
        "dtype": str(arr.dtype),
        "min": _num(fflat.min()) if fflat.size else None,
        "max": _num(fflat.max()) if fflat.size else None,
        "mean": _num(fflat.mean()) if fflat.size else None,
        "channel_stats": ch_stats,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "georeferenced": has_geo,
        "crs": crs,
        "tags_present": sorted(str(k) for k in tags),
    }


def _num(x) -> Optional[float]:
    return None if x is None else float(x)


def profile_mask(path: Path) -> Dict[str, Any]:
    import numpy as np
    import tifffile
    with tifffile.TiffFile(str(path)) as tf:
        arr = np.asarray(tf.asarray())
    arr = arr.astype(np.int64) if arr.dtype != np.int64 else arr
    unique = sorted(int(v) for v in np.unique(arr))
    pos = int((arr > 0).sum())
    frac = pos / arr.size if arr.size else 0.0
    return {
        "path": str(path),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "dtype": str(np.asarray(arr).dtype),
        "unique_values": unique,
        "positive_pixels": pos,
        "positive_fraction": round(float(frac), 6),
        "zeros_only": pos == 0,
    }