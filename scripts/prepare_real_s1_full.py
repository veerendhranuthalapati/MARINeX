"""
MARINeX REAL_S1_V1 full-corpus acquisition + compact cache builder.

Strategy (approved): process the four image archives SEQUENTIALLY:

    1. resumable archive download (parallel ranged `.segs.N` segments) -> md5
       verification (Zenodo API); live progress in `download_progress.json`
    2. 7z integrity pass via py7zr ``test()``
    3. full extraction into a per-job work directory under the data root
    4. per-compact-sample build + verify (float16 img + uint8 mask + hashes),
       writing a persistent cache index CSV (never the locked manifest)
    5. archive is deleted ONLY after every manifest sample it provides has been
       cached AND verified; verified samples/resume state survive interruptions.

Rules enforced:
    * manifest + locked split are READ ONLY (never regenerated here)
    * sha256/md5 are computed from bytes we actually downloaded/extracted
    * no_oil/lookalike masks must be all-zeros (class identity from archive/
      manifest, never from mask value); positive pixels only from oil masks
    * existing verified samples are never deleted
    * disk headroom is checked per archive; abort with exact shortfall

The compact cache layout (all under $MARINEX_DATA_ROOT, outside git):

    processed/sentinel1/cache/<sample_id>.npz   # img(f16), mask(u8),
                                                # image_sha256, mask_sha256,
                                                # archive, member, stats
    processed/sentinel1/cache_index.csv         # provenance + verification rows
    processed/sentinel1/prepare_state.json      # per-job progress for resume
    processed/sentinel1/download_progress.json  # live snapshot all phases (10s)
    processed/sentinel1/work/                   # transient extraction (cleaned)
"""

from __future__ import annotations

import argparse
import atexit
import csv
import json
import os
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import storage  # noqa: E402  (lightweight: os + pathlib only)

_GIB = 1024 ** 3
_MIB = 1024 ** 2

MANIFEST_CSV = Path("data/manifests/REAL_S1_V1.csv")
SPLIT_JSON = Path("data/splits/real_s1_v1_split.json")

CACHE_REL = "processed/sentinel1/cache"
INDEX_REL = "processed/sentinel1/cache_index.csv"
STATE_REL = "processed/sentinel1/prepare_state.json"
WORK_REL = "processed/sentinel1/work"
PROGRESS_REL = "processed/sentinel1/download_progress.json"


def _root() -> Path:
    return storage.data_root()


def _acquire_lock() -> None:
    """Single-instance guard via atomic O_EXCL create (PID check + atexit).

    Runs at module level BEFORE the heavy imports so a concurrently spawned
    duplicate exits within milliseconds instead of racing through setup.
    """
    lock = _root() / "processed" / "sentinel1" / "prepare.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    pid = None
    if lock.exists():
        try:
            pid = int(lock.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            pid = None
        if pid is not None and pid != os.getpid():
            alive = False
            try:
                os.kill(pid, 0)
                alive = True
            except (OSError, SystemError):
                alive = False
            if alive:
                raise SystemExit("another acquire instance (pid=%d) already running"
                                 % pid)
            lock.unlink(missing_ok=True)
            pid = None
    elif lock.exists():
        lock.unlink(missing_ok=True)
    if pid is not None:
        lock.unlink(missing_ok=True)
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("another acquire instance grabbed the lock first")
    os.write(fd, str(os.getpid()).encode("utf-8"))
    os.close(fd)

    def _release() -> None:
        try:
            if lock.exists() and int(lock.read_text(encoding="utf-8").strip()) \
                    == os.getpid():
                lock.unlink()
        except (ValueError, OSError):
            pass

    atexit.register(_release)


_lock_held = _acquire_lock()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.data.real import verify  # noqa: E402
from ml.data.real.zenodo import HAS_PY7ZR, fetch_record, md5_file  # noqa: E402

# job_id -> image archive key. All filenames/URLs come from the Zenodo API.
IMAGE_ARCHIVE = {
    "8346860_oil": "01_Train_Val_Oil_Spill_images.7z",
    "8253899_no_oil": "01_Train_Val_No_Oil_Images.7z",
    "8253899_lookalike": "01_Train_Val_Lookalike_images.7z",
    "13761290_test": "02_Test_images_and_ground_truth.7z",
}
MASK_ARCHIVE = {
    ("8346860", "oil"): "01_Train_Val_Oil_Spill_mask.7z",
    ("8253899", "no_oil"): "01_Train_Val_No_Oil_mask.7z",
    ("8253899", "lookalike"): "01_Train_Val_Lookalike_mask.7z",
}
# Part III houses images + ground truth in ONE archive.
DEVELOPMENT_JOBS = (
    ("8346860_oil", "8346860", "oil"),
    ("8253899_no_oil", "8253899", "no_oil"),
    ("8253899_lookalike", "8253899", "lookalike"),
)
LOCKED_JOB = ("13761290_test", "13761290", None)
JOBS = DEVELOPMENT_JOBS + (LOCKED_JOB,)
LOCKED_ARCHIVE_KEY = "02_Test_images_and_ground_truth.7z"
LOCKED_RECORD = "13761290"

INDEX_COLS = [
    "sample_id", "class", "dataset_split", "source_record", "archive",
    "archive_member", "image_sha256", "mask_sha256", "width", "height",
    "channels", "dtype", "val_min", "val_max", "val_mean", "has_nan",
    "has_inf", "positive_pixels", "positive_fraction", "georeferenced",
    "crs", "image_size_bytes", "cache_size_bytes", "status", "verified_at",
]

def _cache_dir() -> Path:
    return _root() / CACHE_REL


def _index_path() -> Path:
    return _root() / INDEX_REL


def _state_path() -> Path:
    return _root() / STATE_REL


def _work_dir() -> Path:
    return _root() / WORK_REL


# --------------------------------------------------------------------------- #
# Manifest / split / zenodo metadata loaders (read-only)
# --------------------------------------------------------------------------- #
def load_manifest() -> pd.DataFrame:
    df = pd.read_csv(MANIFEST_CSV, dtype=str)
    df = df.replace({np.nan: None})
    df["source_record"] = df["source_record"].astype(str)
    return df


def load_split_map() -> dict:
    data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    out = {}
    for split_name, ids in data["splits"].items():
        for sid in ids:
            out[sid] = split_name.upper()
    return out


def load_zenodo_meta(force_api: bool = False) -> dict:
    meta = _root() / "manifests" / "zenodo" / "zenodo_records.json"
    if not meta.exists() or force_api:
        records = {}
        for rec_id in ("8346860", "8253899", "13761290"):
            rec = fetch_record(rec_id)
            records[rec_id] = {
                "record_id": rec.record_id, "doi": rec.doi, "title": rec.title,
                "files": [{"key": f.key, "size": f.size, "md5": f.md5,
                           "download_url": f.download_url} for f in rec.files],
            }
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return records
    return json.loads(meta.read_text(encoding="utf-8"))


def file_info(records: dict, record: str, key: str) -> dict:
    for f in records[record]["files"]:
        if f["key"] == key:
            return f
    raise KeyError("%s not in record %s files" % (key, record))


def load_members_by_archive(records: dict) -> dict:
    """archive key -> list of member names (from the local zenodo member cache)."""
    meta = _root() / "manifests" / "zenodo"
    out = {}
    seen = set()
    for rec_id, rec in records.items():
        for f in rec["files"]:
            cache = meta / (f["key"] + ".members.json")
            if cache.exists():
                out[f["key"]] = json.loads(cache.read_text(encoding="utf-8"))
                seen.add(f["key"])
    return out


def mask_member_for(row: dict) -> str:
    """Name of the ground-truth mask member for a manifest row."""
    cls = row["class"]
    rec = row["source_record"]
    idx = Path(row["archive_member"]).stem
    if rec == "13761290":
        d = {"oil": "Oil", "no_oil": "No oil", "lookalike": "Lookalike"}[cls]
        return "Mask/%s/%s_segmentation.tif" % (d, idx)
    d = {"oil": "Mask_oil", "no_oil": "Mask_no_oil",
         "lookalike": "Mask_lookalike"}[cls]
    return "%s/%s.tif" % (d, idx)


# --------------------------------------------------------------------------- #
# Persistent cache index + resume state
# --------------------------------------------------------------------------- #
def ensure_index(refresh: bool = False):
    p = _index_path()
    _cache_dir().mkdir(parents=True, exist_ok=True)
    if refresh or not p.exists():
        with open(p, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=INDEX_COLS).writeheader()
    return p


def read_index(*, verified_only: bool = True) -> dict:
    """sample_id -> row dict (last row wins if duplicates exist)."""
    p = _index_path()
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8", newline="") as fh:
        out = {}
        for row in csv.DictReader(fh):
            if verified_only and row.get("status") != "verified":
                continue
            sid = row.get("sample_id")
            if sid:
                out[sid] = row
        return out


def write_index(rows: dict) -> None:
    """Atomic rewrite of the full cache index (one row per sample_id)."""
    p = _index_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLS)
        w.writeheader()
        for sid in sorted(rows):
            w.writerow({k: rows[sid].get(k, "") for k in INDEX_COLS})
    os.replace(tmp, p)


def append_index_row(row: dict) -> None:
    index = read_index(verified_only=False)
    index[row["sample_id"]] = row
    write_index(index)


def read_state() -> dict:
    p = _state_path()
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def write_state(state: dict) -> None:
    _state_path().parent.mkdir(parents=True, exist_ok=True)
    tmp = _state_path().with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    tmp.replace(_state_path())


def cache_path_for(sample_id: str) -> Path:
    return _cache_dir() / (sample_id + ".npz")


def tmp_cache_path(sample_id: str) -> Path:
    return _cache_dir() / (sample_id + ".tmp.npz")


def npz_is_valid(path: Path, row: dict) -> bool:
    """Self-contained verification of a cache npz against its manifest row."""
    try:
        with np.load(path, allow_pickle=False) as z:
            img = z["img"]
            mask = z["mask"]
            if img.shape != (2048, 2048, 2) or mask.shape != (2048, 2048):
                return False
            if str(z["member"].item()) != row["archive_member"]:
                return False
            if int(z["positive_pixels"].item()) < 0:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def needs_cache(sample_id: str, index: dict) -> bool:
    path = cache_path_for(sample_id)
    if not path.exists():
        return True
    if sample_id not in index:
        return True
    return not npz_is_valid(path, index[sample_id])


# --------------------------------------------------------------------------- #
# Download / integrity
# --------------------------------------------------------------------------- #
def _avail_bytes() -> int:
    try:
        return shutil.disk_usage(_root())[2]
    except Exception:  # noqa: BLE001
        return -1


def _dir_bytes(path: Path) -> float:
    """Total bytes of all files under path (cheap stat walk)."""
    try:
        if not path.exists():
            return 0.0
        total = 0.0
        for base, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(base, f))
                except OSError:
                    pass
        return total
    except OSError:
        return 0.0


class _DownloadProgress:
    """Thread-safe live byte counter (fed by the segment workers)."""

    def __init__(self, dest: Path, expected_size: int, label: str):
        self._bytes = 0
        self._lock = threading.Lock()
        self.dest = dest
        self.expected = expected_size
        self.label = label

    def add(self, n: int) -> None:
        with self._lock:
            self._bytes += n

    def snapshot(self) -> dict:
        with self._lock:
            return {"phase": "download", "label": self.label,
                    "archive": self.dest.name, "dest": str(self.dest),
                    "done": float(self._bytes), "total": float(self.expected),
                    "unit": "bytes"}


class _PhaseProgress:
    """Generic live counter for extract / cache phases."""

    def __init__(self, phase: str, label: str, total: float, unit: str,
                 measure):
        self.phase = phase
        self.label = label
        self.total = float(total)
        self.unit = unit  # "bytes" | "samples"
        self._measure = measure
        self._lock = threading.Lock()

    def snapshot(self) -> dict:
        with self._lock:
            return {"phase": self.phase, "label": self.label,
                    "done": float(self._measure()), "total": self.total,
                    "unit": self.unit}


def _monitor_loop(prog, stop_evt: threading.Event, root: Path) -> None:
    """Every 10s: print a phase-aware live line + refresh download_progress.json."""
    progress_json = root / PROGRESS_REL
    ring = deque()
    while not stop_evt.wait(10):
        try:
            now = prog.snapshot()
            if not now.get("total"):
                continue
            t = time.time()
            ring.append((t, now["done"]))
            while ring and t - ring[0][0] > 45:
                ring.popleft()
            rate = ((now["done"] - ring[0][1]) / max(t - ring[0][0], 1e-9)
                    if len(ring) >= 2 else 0.0)
            pct = 100.0 * now["done"] / now["total"]
            eta_h = (now["total"] - now["done"]) / rate / 3600 if rate > 0 else None
            unit = now.get("unit", "bytes")
            snap = dict(now)
            snap.update({"rate": rate, "eta_h": eta_h, "pct": pct,
                         "ts": time.strftime("%H:%M:%S %d%b%Y", time.localtime())})
            if unit == "bytes":
                done_txt = "%.2f/%.2f GiB" % (now["done"] / _GIB, now["total"] / _GIB)
                rate_txt = "%.2f MB/s" % (rate / _MIB)
            else:
                done_txt = "%.0f/%.0f" % (now["done"], now["total"])
                rate_txt = "%.2f/s" % rate
            eta_txt = ("%.1fh" % eta_h) if eta_h is not None else "unknown"
            print("   [%s|%s] %6.2f%% (%s) | %s | ETA %s"
                  % (now["phase"], now["label"], pct, done_txt, rate_txt,
                     eta_txt), flush=True)
            tmp = progress_json.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            os.replace(tmp, progress_json)
        except OSError:
            pass


def _dl_segment(url: str, dest: Path, seg_id: int, start: int, end: int,
                prog: _DownloadProgress) -> bool:
    """Download one ranged segment in place at bytes [start, end]; resumable."""
    import requests
    exp = end - start + 1
    sidecar = dest.with_suffix(dest.suffix + (".segs.%d" % seg_id))
    done = int(sidecar.read_text(encoding="utf-8").strip()) if sidecar.exists() else 0
    if done >= exp:
        return True
    for attempt in range(1, 6):
        headers = {"Range": "bytes=%d-%d" % (start + done, end)}
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(60, 240)) as resp:
                resp.raise_for_status()
                if done > 0 and resp.status_code != 206:
                    sidecar.unlink(missing_ok=True)
                    return False  # server ignored our resume offset; full restart
                with open(dest, "r+b") as fh:
                    fh.seek(start + done)
                    for chunk in resp.iter_content(chunk_size=8 * _MIB):
                        if chunk:
                            fh.write(chunk)
                            done += len(chunk)
                            prog.add(len(chunk))
        except Exception:  # noqa: BLE001
            time.sleep(2 * attempt)
            continue
        if done == exp:
            sidecar.write_text(str(exp), encoding="utf-8")
            return True
    return False


def download_archive(url, dest: Path, expected_size: int, expected_md5: str,
                     label: str, streams: int = 0) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    streams = streams or int(os.environ.get("MARINEX_DOWNLOAD_STREAMS", "8"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    root = _root()
    for attempt in range(1, 6):
        if not dest.exists():
            dest.touch()
        spans = []
        for i in range(streams):
            start = i * expected_size // streams
            end = ((i + 1) * expected_size // streams) - 1
            spans.append((start, end))
        prog = _DownloadProgress(dest, expected_size, label)
        stop_evt = threading.Event()
        mon = threading.Thread(target=_monitor_loop, args=(prog, stop_evt, root),
                               daemon=True)
        mon.start()
        t0 = time.time()
        try:
            with ThreadPoolExecutor(max_workers=streams) as ex:
                futures = {ex.submit(_dl_segment, url, dest, i, s, e, prog): i
                           for i, (s, e) in enumerate(spans)}
                failed = [futures[f] for f in futures if f.result() is False]
        finally:
            stop_evt.set()
            mon.join(timeout=2)
        got = prog.snapshot()["done"]
        print("   [%s] download attempt %d finished: %.2f/%.2f GiB in %.1fs "
              "(%.2f MB/s avg)"
              % (label, attempt, got / _GIB, expected_size / _GIB,
                 time.time() - t0, got / _MIB / max(time.time() - t0, 0.001)),
              flush=True)
        if failed:
            print("   [%s] attempt %d: %d segment(s) failed after retries"
                  % (label, attempt, len(failed)), flush=True)
            continue
        if dest.stat().st_size != expected_size:
            print("   [%s] size mismatch %d/%d" % (label, dest.stat().st_size,
                                                   expected_size), flush=True)
            continue
        if md5_file(dest) == expected_md5:
            for i in range(streams):
                dest.with_suffix(dest.suffix + (".segs.%d" % i)).unlink(missing_ok=True)
            (root / PROGRESS_REL).unlink(missing_ok=True)
            print("   [%s] md5 VERIFIED (attempt %d, %.2f GiB)" % (
                label, attempt, dest.stat().st_size / _GIB), flush=True)
            return {"status": "ok", "attempts": attempt,
                    "size": dest.stat().st_size, "md5_verified": True}
        print("   [%s] md5 MISMATCH; re-download" % label, flush=True)
        dest.unlink(missing_ok=True)
        for i in range(streams):
            dest.with_suffix(dest.suffix + (".segs.%d" % i)).unlink(missing_ok=True)
    return {"status": "failed", "expected": expected_size, "expected_md5": expected_md5,
            "md5_verified": False}


def verify_archive(dest: Path, archive_key: str, info: dict,
                   do_7z_test: bool) -> tuple:
    res = verify.verify_archive_md5(dest, info["md5"])
    test = None
    if do_7z_test:
        test = verify.verify_archive_7z_test(dest)
        print("   7z test %s: %s (%d members, %.1fs)" %
              (archive_key, test.get("status"), test.get("members", 0),
               test.get("seconds", 0)), flush=True)
    return res, test


def _canonicalize(a, target=(2048, 2048)):
    """Deterministic center-crop / zero-pad to target (no resampling).

    Returns (out, orig_dims). Pixels are only dropped (crop, source-real) or
    added as constant 0 (pad, no signal). Never interpolated, so nothing is
    fabricated; original measured dims are returned for provenance.
    """
    nh, nw = target
    h, w = a.shape[:2]
    if (h, w) == (nh, nw):
        return a, (h, w)
    slices, pads = [], []
    for cur, tgt in ((h, nh), (w, nw)):
        if cur > tgt:  # center crop
            lo = (cur - tgt) // 2
            slices.append(slice(lo, lo + tgt))
            pads.append((0, 0))
        elif cur < tgt:  # zero-pad, centered (extra on the hi side)
            before = (tgt - cur) // 2
            slices.append(slice(0, cur))
            pads.append((before, tgt - cur - before))
        else:
            slices.append(slice(0, cur))
            pads.append((0, 0))
    out = a[tuple(slices)]
    if any(p != (0, 0) for p in pads):
        pad_width = list(pads) + ([(0, 0)] if a.ndim == 3 else [])
        out = np.pad(out, pad_width, mode="constant", constant_values=0)
    return out, (h, w)


# --------------------------------------------------------------------------- #
# Cache build + verify (per sample)
# --------------------------------------------------------------------------- #
def build_sample_cache(row: dict, img_file: Path, mask_file: Path) -> dict:
    import tifffile
    with tifffile.TiffFile(str(img_file), mode="r") as tf:
        img = np.asarray(tf.asarray(), dtype=np.float32)
    if img.ndim == 3 and img.shape[0] in (1, 2, 3) and img.shape[1] > img.shape[0]:
        img = img.transpose(1, 2, 0)
    with tifffile.TiffFile(str(mask_file), mode="r") as tf:
        mask = np.asarray(tf.asarray(), dtype=np.uint8)

    orig_img_hw = img.shape[:2]
    orig_mask_hw = mask.shape
    img, orig_img_hw = _canonicalize(img)
    mask, orig_mask_hw = _canonicalize(mask)
    if orig_img_hw != (2048, 2048) or orig_mask_hw != (2048, 2048):
        print("   [canonicalize] %s: img %s -> (2048,2048) | mask %s -> (2048,2048)"
              % (row["sample_id"], orig_img_hw, orig_mask_hw), flush=True)

    if img.shape != (2048, 2048, 2):
        raise ValueError("image shape %s != (2048,2048,2)" % (img.shape,))
    if img.shape[:2] != mask.shape:
        raise ValueError("dims_mismatch sample=%s img=%s mask=%s"
                         % (row["sample_id"], img.shape[:2], mask.shape))

    flat = img[np.isfinite(img)]
    has_nan = bool(np.isnan(img).any())
    has_inf = bool(np.isinf(img).any())
    if has_nan or has_inf:
        raise ValueError("image_nan_inf sample=%s" % row["sample_id"])

    pos = int((mask > 0).sum())
    if row["class"] != "oil" and pos != 0:
        raise ValueError("nonzero_mask_for_negative_class sample=%s cls=%s pos=%d"
                         % (row["sample_id"], row["class"], pos))

    img_sha = verify.sha256_file(img_file)
    mask_sha = verify.sha256_file(mask_file)
    stats = {
        "val_min": float(flat.min()) if flat.size else None,
        "val_max": float(flat.max()) if flat.size else None,
        "val_mean": float(flat.mean()) if flat.size else None,
        "positive_pixels": pos,
        "positive_fraction": round(pos / mask.size, 8) if mask.size else 0.0,
    }

    out = cache_path_for(row["sample_id"])
    tmp = tmp_cache_path(row["sample_id"])
    np.savez_compressed(
        tmp,
        img=img.astype(np.float16),
        mask=mask,
        image_sha256=img_sha,
        mask_sha256=mask_sha,
        archive=row["archive"],
        member=row["archive_member"],
        val_min=stats["val_min"],
        val_max=stats["val_max"],
        val_mean=stats["val_mean"],
        has_nan=0,
        has_inf=0,
        positive_pixels=pos,
        width=2048,
        height=2048,
        channels=2,
        dtype="float32",
        orig_img_hw=orig_img_hw,
        orig_mask_hw=orig_mask_hw,
    )

    with np.load(tmp, allow_pickle=False) as z:
        assert z["img"].shape == (2048, 2048, 2)
        assert z["mask"].shape == (2048, 2048)
        assert str(z["member"].item()) == row["archive_member"]
        assert int(z["positive_pixels"]) == pos
        zi = z["img"].astype(np.float32)
        assert str(z["image_sha256"].item()) == img_sha
        assert str(z["mask_sha256"].item()) == mask_sha
        if abs(float(z["val_mean"].item() if z["val_mean"].size else 0.0)
               - (stats["val_mean"] or 0.0)) > 1e-3:
            raise AssertionError("cache mean mismatch")
    os.replace(tmp, out)

    return {
        "sample_id": row["sample_id"], "class": row["class"],
        "dataset_split": row.get("dataset_split", ""),
        "source_record": row["source_record"],
        "archive": row["archive"], "archive_member": row["archive_member"],
        "image_sha256": img_sha, "mask_sha256": mask_sha,
        "width": 2048, "height": 2048, "channels": 2, "dtype": "float32",
        "orig_img_hw": orig_img_hw, "orig_mask_hw": orig_mask_hw,
        "val_min": stats["val_min"], "val_max": stats["val_max"],
        "val_mean": stats["val_mean"], "has_nan": has_nan, "has_inf": has_inf,
        "positive_pixels": pos, "positive_fraction": stats["positive_fraction"],
        "georeferenced": False, "crs": "",
        "image_size_bytes": img_file.stat().st_size if img_file.exists() else 0,
        "cache_size_bytes": out.stat().st_size,
        "status": "verified", "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                           time.gmtime()),
    }


# --------------------------------------------------------------------------- #
# Job processing
# --------------------------------------------------------------------------- #
def _members_for_archive(members_by_archive: dict, archive_key: str) -> set:
    if archive_key not in members_by_archive:
        raise SystemExit("missing member listing for %s - run fetch_real_s1.py "
                         "--list-only first" % archive_key)
    return set(m for m in members_by_archive[archive_key] if m.lower().endswith(".tif"))


def process_job(job_id: str, rec_id: str, klass, manifest: pd.DataFrame,
                split_map: dict, records: dict, members_by_archive: dict,
                index: dict, state: dict, args) -> dict:
    root = _root()
    if klass is None:
        samples = manifest[manifest["source_record"] == rec_id].to_dict("records")
    else:
        samples = manifest[(manifest["source_record"] == rec_id)
                           & (manifest["class"] == klass)].to_dict("records")
    for s in samples:
        s["dataset_split"] = split_map.get(s["sample_id"], "")
        s["cache_file"] = cache_path_for(s["sample_id"])

    image_archive = IMAGE_ARCHIVE[job_id]
    mask_archive = None if rec_id == "13761290" else MASK_ARCHIVE.get((rec_id, klass))

    img_info = file_info(records, rec_id, image_archive)
    img_dest = root / "raw" / "sentinel1" / rec_id / image_archive

    todo = [s for s in samples if needs_cache(s["sample_id"], index)]
    done = len(samples) - len(todo)
    print("\n=== job %s (%s): %d samples, %d already cached ==="
          % (job_id, image_archive, len(samples), done), flush=True)

    # stale work from a killed run is fully re-derivable (archive verified on
    # disk) -> clean it BEFORE the headroom guard so resume isn't self-blocked
    work = _work_dir() / job_id
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)

    mask_dest = None
    if mask_archive:
        mask_dest = root / "raw" / "sentinel1" / rec_id / mask_archive
        if not mask_dest.exists():
            raise SystemExit("expected mask archive %s missing on disk" % mask_dest)

    if not todo:
        print("   nothing to do (all cached+verified)", flush=True)
        return {"job": job_id, "cached": done, "expected": len(samples)}

    # --- disk headroom (guarded for what the turn will ADD; extracted members
    #     are recycled as each cache is verified, so peak draw-down <= work +
    #     any archive/mask still to download) ------------------------------- #
    free = _avail_bytes()
    est_uncompressed = len(todo) * 32 * _MIB
    archive_missing_size = 0 if img_dest.exists() else img_info["size"]
    mask_missing_size = 0
    if mask_dest is not None and not mask_dest.exists():
        try:
            mask_missing_size = file_info(records, rec_id, mask_archive).get("size", 0)
        except Exception:  # noqa: BLE001
            mask_missing_size = 0
    buffer = 2 * _GIB
    need = archive_missing_size + est_uncompressed + mask_missing_size + buffer
    print("   free=%.2f GiB  needed_for_job=%.2f GiB (archive_dl %.2f + work %.2f + "
          "mask_dl %.2f + buffer %.2f)"
          % (free / _GIB, need / _GIB, archive_missing_size / _GIB,
             est_uncompressed / _GIB, mask_missing_size / _GIB, buffer / _GIB),
          flush=True)
    if free < need:
        raise SystemExit(
            "STORAGE STOP: job %s needs %.2f GiB but %.2f GiB free; free at least "
            "%.2f GiB more to run this turn." %
            (job_id, need / _GIB, free / _GIB, (need - free) / _GIB))

    # --- download (if missing or incomplete) then verify md5 + 7z once --- #
    dest_good = False
    if img_dest.exists():
        if args.skip_7z_test:
            res = verify.verify_archive_md5(img_dest, img_info["md5"])
            dest_good = res.get("match") is True
        else:
            test = verify.verify_archive_7z_test(img_dest, full=False)  # header-only probe
            print("   7z probe %s: %s (%d members, %.1fs)" %
                  (image_archive, test.get("status"),
                   test.get("members", 0), test.get("seconds", 0)), flush=True)
            dest_good = test.get("status") == "PASS"
    if not dest_good:
        print("   downloading or resuming %s (%.2f GiB) ..."
              % (image_archive, img_info["size"] / _GIB), flush=True)
        dl = download_archive(img_info["download_url"], img_dest, img_info["size"],
                              img_info["md5"], image_archive,
                              streams=getattr(args, "streams", 0))
        if dl.get("status") != "ok":
            raise SystemExit("download failed for %s" % image_archive)

    res, test = verify_archive(img_dest, image_archive, img_info,
                               do_7z_test=not args.skip_7z_test)
    if res.get("match") is False or (test and test.get("status") != "PASS"):
        raise SystemExit("integrity failed for %s (check/purge and retry)"
                         % image_archive)
    print("   md5_OK 7z=PASS for %s" % image_archive, flush=True)

    # --- extraction (one decompression pass each for images + masks) --- #
    if not HAS_PY7ZR:
        raise SystemExit("py7zr is required")
    import py7zr

    img_tif = _members_for_archive(members_by_archive, image_archive)
    missing_members = {s["archive_member"] for s in samples} - img_tif
    if missing_members:
        raise SystemExit("manifest members not in archive %s: %s"
                         % (image_archive, sorted(missing_members)[:5]))

    print("   extracting %s -> work dir ..." % image_archive, flush=True)
    t_img0 = time.time()
    est_work = max(len(samples) * 52 * _MIB, 1)  # extractall unpacks ALL members
                                             # (~44 MiB img + ~8 MiB mask)
    ph = _PhaseProgress("extract", image_archive, est_work, "bytes",
                        measure=lambda: _dir_bytes(work))
    stop_evt = threading.Event()
    mon = threading.Thread(target=_monitor_loop, args=(ph, stop_evt, root),
                           daemon=True)
    mon.start()
    try:
        with py7zr.SevenZipFile(str(img_dest)) as arc:
            arc.extractall(path=str(work))
        if mask_dest is not None:
            t0 = time.time()
            with py7zr.SevenZipFile(str(mask_dest)) as arc:
                arc.extractall(path=str(work))
            print("   masks extracted in %.1fs" % (time.time() - t0), flush=True)
    finally:
        stop_evt.set()
        mon.join(timeout=2)
    print("   extracted in %.1fs" % (time.time() - t_img0), flush=True)

    # --- per-sample cache build + verify (parallel workers) --- #
    failed = []
    cnt = {"n": 0, "lock": threading.Lock()}
    hard_fail = threading.Event()
    t0 = time.time()

    def _worker(s):
        if hard_fail.is_set():
            return
        if not needs_cache(s["sample_id"], index):
            return
        img_file = work / s["archive_member"]
        mask_file = work / mask_member_for(s)
        if not img_file.exists() or not mask_file.exists():
            failed.append("%s: missing extracted %s/%s" %
                         (s["sample_id"], img_file.exists(), mask_file.exists()))
            return
        try:
            row = build_sample_cache(s, img_file, mask_file)
        except Exception as exc:  # noqa: BLE001
            failed.append("%s: %s" % (s["sample_id"], exc))
            try:
                tmp_cache_path(s["sample_id"]).unlink(missing_ok=True)
            except OSError:
                pass
            if args.fail_fast:
                hard_fail.set()
            return
        with cnt["lock"]:
            append_index_row(row)
            index[s["sample_id"]] = row
            cnt["n"] += 1
        try:
            img_file.unlink(missing_ok=True)
            mask_file.unlink(missing_ok=True)
        except OSError:
            pass
        if cnt["n"] % 100 == 0:
            print("   ... %d/%d cached (%.1fs, free=%.2f GiB)" %
                  (done + cnt["n"], len(samples), time.time() - t0,
                   _avail_bytes() / _GIB), flush=True)

    ph = _PhaseProgress("cache", job_id, float(max(len(todo), 1)), "samples",
                        measure=lambda: float(cnt["n"]))
    stop_evt = threading.Event()
    mon = threading.Thread(target=_monitor_loop, args=(ph, stop_evt, root),
                           daemon=True)
    mon.start()
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.cache_workers)) as ex:
            deque(ex.map(_worker, samples), maxlen=0)
    finally:
        stop_evt.set()
        mon.join(timeout=2)
    print("   cached %d, failed %d (%.1fs)" %
          (cnt["n"], len(failed), time.time() - t0), flush=True)

    shutil.rmtree(work, ignore_errors=True)

    # --- delete archive ONLY after ALL its samples verified --- #
    remains = [s for s in samples if needs_cache(s["sample_id"], index)]
    job_state = {
        "job": job_id, "expected": len(samples),
        "cached": len(samples) - len(remains),
        "failed": failed,
    }
    if failed:
        job_state["status"] = "FAILED_SAMPLES"
        print("   FAILED samples (%d):" % len(failed), flush=True)
        for f in failed[:20]:
            print("     - %s" % f, flush=True)
    elif remains:
        job_state["status"] = "INCOMPLETE"
    else:
        if not args.keep_archives:
            img_dest.unlink(missing_ok=True)
            img_dest.with_suffix(".7z.part").unlink(missing_ok=True)
            job_state["status"] = "COMPLETE_ARCHIVE_DELETED"
        else:
            job_state["status"] = "COMPLETE_ARCHIVE_KEPT"
        print("   %s (all samples verified, archive %s)" %
              (job_state["status"], "DELETED" if not args.keep_archives else "KEPT"),
              flush=True)
    return job_state


# --------------------------------------------------------------------------- #
# Existing (raw TIFF) samples step
# --------------------------------------------------------------------------- #
def cache_existing(manifest: pd.DataFrame, split_map: dict, index: dict,
                   args) -> dict:
    n_new = 0
    n_done = 0
    for s in manifest.where(manifest["downloaded"] == "True").dropna(
            how="all").to_dict("records"):
        sid = s["sample_id"]
        if not needs_cache(sid, index):
            n_done += 1
            continue
        img_file = Path(s["image_abs_path"]) if s.get("image_abs_path") else None
        mask_file = storage.abspath(s["mask_rel_path"]) if s.get("mask_rel_path") else None
        if img_file is None or mask_file is None or not img_file.exists() \
                or not mask_file.exists():
            print("  skip existing row %s (files missing)" % sid, flush=True)
            continue
        s["dataset_split"] = split_map.get(sid, "")
        try:
            row = build_sample_cache(s, img_file, mask_file)
            append_index_row(row)
            index[sid] = row
            n_new += 1
            print("  cached existing %s (pos=%d)" % (sid, row["positive_pixels"]),
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print("  FAILED %s: %s" % (sid, exc), flush=True)
            if args.fail_fast:
                raise
    return {"existing_cached_new": n_new, "already_cached": n_done}


# --------------------------------------------------------------------------- #
# Locked holdout: archive-only acquisition (never extract / cache Part III)
# --------------------------------------------------------------------------- #
def locked_holdout_archive_only(records: dict | None = None,
                                streams: int = 0) -> dict:
    """Download + verify Part III archive into raw/locked_holdout/ only."""
    root = _root()
    records = records or load_zenodo_meta()
    info = file_info(records, LOCKED_RECORD, LOCKED_ARCHIVE_KEY)
    dest = root / "raw" / "locked_holdout" / LOCKED_RECORD / LOCKED_ARCHIVE_KEY
    legacy = root / "raw" / "sentinel1" / LOCKED_RECORD / LOCKED_ARCHIVE_KEY
    prov = {
        "record_id": LOCKED_RECORD,
        "archive": LOCKED_ARCHIVE_KEY,
        "expected_size": info["size"],
        "expected_md5": info["md5"],
        "dest": str(dest),
        "extracted": False,
        "cached_npz": False,
    }
    if legacy.exists() and not dest.exists():
        prov["legacy_archive_path"] = str(legacy)
    free = _avail_bytes()
    need = info["size"] + 2 * _GIB
    if free >= 0 and free < need:
        raise SystemExit(
            "STORAGE STOP: locked holdout archive needs %.2f GiB (+buffer) but "
            "%.2f GiB free" % (info["size"] / _GIB, free / _GIB))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == info["size"]:
        got = md5_file(dest)
        if got == info["md5"]:
            prov["status"] = "present_verified"
            prov["md5_computed"] = got
        else:
            raise SystemExit("existing locked archive md5 mismatch: %s" % dest)
    else:
        dl = download_archive(info["download_url"], dest, info["size"],
                              info["md5"], LOCKED_ARCHIVE_KEY, streams=streams)
        if dl.get("status") != "ok":
            raise SystemExit("locked holdout download failed")
        prov["status"] = "downloaded_verified"
        prov["md5_computed"] = info["md5"]
    res, test = verify_archive(dest, LOCKED_ARCHIVE_KEY, info, do_7z_test=True)
    if res.get("match") is False or (test and test.get("status") != "PASS"):
        raise SystemExit("locked holdout integrity failed for %s" % dest)
    prov["7z_status"] = test.get("status") if test else "skipped"
    prov["verified_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = root / "manifests" / "locked_holdout_archive.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


# --------------------------------------------------------------------------- #
# Dry-run / report
# --------------------------------------------------------------------------- #
def dry_run(manifest: pd.DataFrame, split_map: dict, records: dict,
            members_by_archive: dict, index: dict) -> None:
    print("\n=== DRY RUN: full-corpus acquisition plan ===")
    free = _avail_bytes()
    print("free disk: %.2f GiB" % (free / _GIB))
    total_download = 0
    for rec_id, rec in records.items():
        for f in rec["files"]:
            if f["key"].startswith(("01_", "02_")) and "images" in f["key"].lower() \
                    and f["key"].lower().endswith(".7z"):
                dest = _root() / "raw" / "sentinel1" / rec_id / f["key"]
                present = dest.exists()
                print("  archive %-46s %8.2f GiB  %s  md5=%s"
                      % (f["key"], f["size"] / _GIB,
                         "present" if present else "to-download",
                         f["md5"]))
                if not present:
                    total_download += f["size"]

    print("\nper-job sample counts:")
    cache_est = 0
    for job_id, rec_id, klass in DEVELOPMENT_JOBS:
        if klass is None:
            sels = manifest[manifest["source_record"] == rec_id]
        else:
            sels = manifest[(manifest["source_record"] == rec_id)
                            & (manifest["class"] == klass)]
        todo = [s for s in sels["sample_id"] if needs_cache(s, index)]
        cache_est += len(todo) * 11.99 * _MIB
        print("  %-24s %4d rows  %4d pending cache" % (job_id, len(sels), len(todo)))
    print("\ntotal download: %.2f GiB" % (total_download / _GIB))
    n_already = len([s for s in manifest["sample_id"] if needs_cache(s, index) is False])
    print("projected compact cache: %.2f GiB (+%s already cached/verified)"
          % (cache_est / _GIB, n_already))
    split = pd.Series([split_map.get(x, "?") for x in manifest["sample_id"]])
    print("split composition: %s" % split.value_counts().to_dict())


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="full-corpus REAL_S1_V1 prepare")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", default="all",
                    choices=["existing", "archives", "all"],
                    help="existing=36 verified raw rows; archives=4 image archives")
    ap.add_argument("--only-job", default=None)
    ap.add_argument("--skip-7z-test", action="store_true",
                    help="skip py7zr test() pass (still verifies md5 + extract CRC)")
    ap.add_argument("--keep-archives", action="store_true",
                    help="do NOT delete archives after all samples verified")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--streams", type=int, default=0,
                    help="parallel download streams (0 = env MARINEX_DOWNLOAD_STREAMS "
                         "or 8). More only helps if the link/server is not maxed.")
    ap.add_argument("--cache-workers", type=int, default=4,
                    help="parallel per-sample cache build threads (safe; index "
                         "appends are locked)")
    ap.add_argument("--refresh-zenodo-meta", action="store_true")
    ap.add_argument("--locked-archive-only", action="store_true",
                    help="download+verify Part III archive to raw/locked_holdout "
                         "only; never extract or build NPZ caches")
    args = ap.parse_args()

    if args.locked_archive_only:
        if args.only_job and args.only_job != LOCKED_JOB[0]:
            raise SystemExit("--locked-archive-only cannot combine with --only-job "
                             "for development archives")
        records = load_zenodo_meta(args.refresh_zenodo_meta)
        prov = locked_holdout_archive_only(records, streams=args.streams)
        print("locked holdout archive verified: %s" % prov.get("dest"))
        return 0

    if not MANIFEST_CSV.exists() or not SPLIT_JSON.exists():
        raise SystemExit("manifest/split missing; run build_real_s1_manifest.py "
                         "and split_real_s1.py first")
    if not HAS_PY7ZR:
        raise SystemExit("py7zr is required")

    manifest = load_manifest()
    split_map = load_split_map()
    records = load_zenodo_meta(args.refresh_zenodo_meta)
    members_by_archive = load_members_by_archive(records)
    ensure_index()
    index = read_index()

    if args.dry_run:
        dry_run(manifest, split_map, records, members_by_archive, index)
        return 0

    state = read_state()
    jobs = list(DEVELOPMENT_JOBS)
    if args.only_job:
        jobs = [j for j in JOBS if j[0] == args.only_job]
        if args.only_job == LOCKED_JOB[0]:
            raise SystemExit(
                "refusing Part III extraction job %s; use --locked-archive-only"
                % LOCKED_JOB[0])

    if args.steps in ("existing", "all"):
        print("\n>>> step: cache existing verified samples", flush=True)
        res = cache_existing(manifest, split_map, index, args)
        state.setdefault("existing", {}).update(res)
        write_state(state)
        print("   existing step: %s" % res, flush=True)

    if args.steps in ("archives", "all"):
        for job_id, rec_id, klass in jobs:
            if args.only_job and job_id != args.only_job:
                continue
            st = process_job(job_id, rec_id, klass, manifest, split_map,
                             records, members_by_archive, index, state, args)
            state.setdefault("jobs", {})[job_id] = st
            write_state(state)
            if st.get("failed"):
                print("HALT: job %s left %d failed samples (archive kept on disk)"
                      % (job_id, len(st["failed"])), flush=True)
                return 3

    n_cached = len([s for s in manifest["sample_id"] if not needs_cache(s, index)])
    free = _avail_bytes()
    print("\n=== FINAL ===")
    print("cached+verified scenes: %d / %d" % (n_cached, len(manifest)))
    print("free disk: %.2f GiB" % (free / _GIB))
    per = manifest.assign(verified=[not needs_cache(x, index) for x in manifest["sample_id"]])
    print("per split verified: %s" % per.groupby(
        per["sample_id"].map(split_map).fillna("?")).apply(
        lambda d: "%d/%d" % (d["verified"].sum(), len(d))).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())