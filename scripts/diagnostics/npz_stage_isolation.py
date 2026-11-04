"""Bounded, subprocess-isolated forensic probe: REAL_S1 NPZ decode stages A-G.

INCIDENT B ONLY (CPU-side NPZ decode native crash). This script is a pure
diagnostic: it reads nothing new, writes only its JSON report, executes each
stage A..G in its OWN child subprocess so a native access violation in one
child cannot prevent the next stage from running.

Stages (each in its own subprocess):
  A  zipfile.ZipFile open + namelist()
  B  zipfile testzip()  (CRC pass; a returned member name is NOT a crash)
  C  zf.read(name) independently for every member (decompression/read)
  D  raw NumPy load of the IMG member (not the production helper)
  E  raw NumPy load of the MASK member (not the production helper)
  F  REAL production  ml.data.real.dataset.load_npz_member
  G  REAL production  scripts.real_s1_train._load_pair  (real manifest row)

Status vocabulary: PASS | FAILED | CRASHED | TIMEOUT
  FAILED   = ordinary Python-level exception (child exits 2 with marker)
  CRASHED  = abnormal native termination / nonzero native exit code
  TIMEOUT  = child exceeded the subprocess timeout (default 30 s)
  SKIPPED  = only when an environmental prerequisite makes execution impossible

Usage:
  python scripts/diagnostics/npz_stage_isolation.py --file <npz> [--neighbors 5]
       (orchestrator: resolves target + neighborhood from REAL manifest/split,
        runs every stage in its own subprocess, writes the JSON report)

Every child prints a flushed "[STAGE X][PRE] ..." line BEFORE its operation so
the parent always knows which operation a dead child was attempting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MANIFEST_CSV = REPO_ROOT / "data" / "manifests" / "REAL_S1_V1.csv"
SPLIT_JSON = REPO_ROOT / "data" / "splits" / "real_s1_v1_split.json"

TARGET_SAMPLE_ID = "R8346860_oil_00255.tif"
STAGES = ("A", "B", "C", "D", "E", "F", "G")
DEFAULT_TIMEOUT_S = 30.0


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_map_from_file():
    sm = {}
    if SPLIT_JSON.exists():
        data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
        for split_name, sids in data.get("splits", {}).items():
            for sid in sids:
                sm[sid] = split_name.upper()
    return sm


def production_available_rows():
    from ml.data.real.dataset import available_rows
    from ml.data.real.storage import data_root

    data_root()
    return available_rows(MANIFEST_CSV)


def manifest_ordinal(sample_id: str) -> int:
    """1-based line ordinal of the sample_id in the REAL manifest CSV."""
    if not MANIFEST_CSV.exists():
        return -1
    n = 0
    with MANIFEST_CSV.open(encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        for rec in rd:
            n += 1
            if rec.get("sample_id") == sample_id:
                return n
    return -1


def resolve_rows(split_map):
    rows = production_available_rows()
    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    return rows, train_rows


def build_file_specs(target_id: str, split_map) -> list:
    """Return [{sample_id, manifest_index, train_index, path, attrs}] for the
    target + ~5 TRAIN rows before and after (nearest available bounds)."""
    _, train_rows = resolve_rows(split_map)
    order = [r.sample_id for r in train_rows]
    if target_id not in order:
        raise SystemExit("target %r not in TRAIN ordering" % target_id)
    target_pos = order.index(target_id)
    lo = max(0, target_pos - 5)
    hi = min(len(order) - 1, target_pos + 5)
    chosen = order[lo:hi + 1]

    from ml.data.real.dataset import default_cache_dir

    cache = default_cache_dir()
    specs = []
    for sid in chosen:
        manifest_idx = manifest_ordinal(sid)
        train_idx = order.index(sid) + 1
        row = next(r for r in train_rows if r.sample_id == sid)
        # INCIDENT B context: TEST B crashed decoding the NPZ cache file, not
        # the raw TIFF. Always resolve the .npz cache path so every stage runs
        # against the exact operation that failed.
        path = cache / (sid + ".npz")
        specs.append({
            "sample_id": sid,
            "manifest_index": manifest_idx,
            "train_index": train_idx,
            "path": str(path),
            "attrs": {
                "sample_id": sid,
                "image_abs_path": str(path),
                "mask_rel_path": row.mask_rel_path,
                "positive_pixels": row.positive_pixels,
                "width": row.width,
                "height": row.height,
            },
        })
    return specs


# --------------------------------------------------------------------------- #
# Child stubs
# --------------------------------------------------------------------------- #
def _detect_member(names, kind):
    cand = [n for n in names if n.lower().endswith(".npy")]
    want = {"img": "img", "mask": "mask"}[kind]
    hits = [n for n in cand if want in n.lower()]
    return hits[0] if hits else None


def child_a(path):
    from zipfile import ZipFile
    with ZipFile(str(path)) as zf:
        names = zf.namelist()
    print("[STAGE A][RESULT] member_count=%d names=%s" % (len(names), json.dumps(names)),
          flush=True)
    return names


def child_b(path):
    from zipfile import ZipFile
    with ZipFile(str(path)) as zf:
        bad = zf.testzip()
    print("[STAGE B][RESULT] zip_test_failed_member=%r" % (bad,), flush=True)


def child_c(path):
    from zipfile import ZipFile
    out = []
    with ZipFile(str(path)) as zf:
        for name in zf.namelist():
            info = zf.getinfo(name)
            raw = zf.read(name)
            out.append({"member": name, "compress_size": info.compress_size,
                        "file_size": info.file_size, "bytes_returned": len(raw)})
    print("[STAGE C][RESULT] " + json.dumps(out), flush=True)


def _load_img_member_raw(path, kind):
    import numpy as np
    from zipfile import ZipFile
    with ZipFile(str(path)) as zf:
        names = zf.namelist()
    member = _detect_member(names, kind)
    print("[%s] detected_member=%s candidates=%s"
          % (kind.upper(), member, json.dumps(names)), flush=True)
    with ZipFile(str(path)) as zf:
        raw = zf.read(member)
    mechanism = ("ZipFile.read(member) -> %d bytes -> np.load(io.BytesIO(raw), "
                 "allow_pickle=False, max_header_size=10000000)" % len(raw))
    arr = np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=10000000)
    shape = tuple(arr.shape)
    return {"member": member, "mechanism": mechanism, "array": arr,
            "shape": shape, "dtype": str(arr.dtype), "ndim": int(arr.ndim),
            "size": int(arr.size)}


def child_d(path):
    import numpy as np
    res = _load_img_member_raw(path, "img")
    arr = res.pop("array")
    ii = int(np.isnan(arr).sum())
    inf = int(np.isinf(arr).sum())
    res.update({"finite_nan": ii, "finite_inf": inf})
    print("[STAGE D][RESULT] " + json.dumps(res), flush=True)


def child_e(path):
    import numpy as np
    res = _load_img_member_raw(path, "mask")
    arr = res.pop("array")
    ii = int(np.isnan(arr).sum())
    res.update({"finite_nan": ii})
    print("[STAGE E][RESULT] " + json.dumps(res), flush=True)


def child_f(path):
    from ml.data.real.dataset import load_npz_member
    mod = load_npz_member.__module__
    qual = getattr(load_npz_member, "__qualname__", load_npz_member.__name__)
    img = load_npz_member(str(path), "img.npy", dtype=None)
    mask = load_npz_member(str(path), "mask.npy", dtype=None)
    print("[STAGE F][RESULT] module=%s function=%s "
          "img_shape=%s img_dtype=%s mask_shape=%s mask_dtype=%s"
          % (mod, qual, tuple(img.shape), img.dtype,
             tuple(mask.shape), mask.dtype), flush=True)


def child_g(path, attrs):
    import numpy as np
    from scripts.real_s1_train import _load_pair
    mod = _load_pair.__module__
    qual = getattr(_load_pair, "__qualname__", _load_pair.__name__)

    class _Row:
        def __init__(self, a):
            self.sample_id = a.get("sample_id")
            self.image_abs_path = a.get("image_abs_path")
            self.mask_rel_path = a.get("mask_rel_path")
            self.positive_pixels = a.get("positive_pixels")
            self.width = a.get("width")
            self.height = a.get("height")

    img, mask = _load_pair(_Row(attrs))
    if img is None:
        raise RuntimeError("_load_pair returned (None, None)")
    print("[STAGE G][RESULT] module=%s function=%s img_shape=%s img_dtype=%s "
          "mask_shape=%s mask_dtype=%s img_vals min=%f max=%f"
          % (mod, qual, tuple(img.shape), img.dtype, tuple(mask.shape),
             mask.dtype, float(np.min(img)), float(np.max(img))), flush=True)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def run_child_stage(pyexe, script, stage, spec, timeout_s) -> dict:
    cmd = [str(pyexe), str(script), "--child", "--stage", stage,
           "--file", spec["path"], "--row-sample", spec["sample_id"]]
    if stage == "G":
        cmd += ["--row", json.dumps(spec["attrs"])]
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT), text=True, errors="replace")
    status, timeout_hit = "PASS", False
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timeout_hit = True
        proc.kill()
        out, err = proc.communicate()
    rc = proc.returncode
    duration = round(time.time() - t0, 3)
    if timeout_hit:
        status = "TIMEOUT"
    elif rc == 0:
        status = "PASS"
    elif rc == 2:
        status = "FAILED"
    else:
        status = "CRASHED"
    exc_code = None
    if rc is not None and rc != 0 and rc != 2:
        exc_code = "0x%08X" % (rc & 0xFFFFFFFF)
    print("[PARENT][stage=%s] rc=%s (%s) status=%s dur=%.3fs"
          % (stage, rc, exc_code, status, duration), flush=True)
    return {"status": status, "return_code": rc, "exception_code": exc_code,
            "duration_s": duration, "timeout_hit": timeout_hit,
            "stdout": (out or "") or None, "stderr": (err or "") or None}


def env_record():
    import numpy
    rec = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "numpy_version": numpy.__version__,
        "torch_version": None,
        "platform": platform.platform(),
        "architecture": str(platform.architecture()),
    }
    try:
        import torch
        rec["torch_version"] = torch.__version__ if hasattr(torch, "__version__") else "installed"
    except Exception:
        rec["torch_version"] = None
    return rec


def build_report_header():
    from ml.data.real.storage import data_root
    header = {
        "diagnostic": "npz_stage_isolation (INCIDENT B: CPU-side NPZ decode)",
        "started_at": None,
        "finished_at": None,
        "python": None,
        "numpy_version": None,
        "torch_version": None,
        "platform": None,
        "architecture": None,
        "executable": sys.executable,
        "working_directory": str(Path.cwd()),
        "repository_root": str(REPO_ROOT),
        "data_root": str(data_root()),
        "manifest": str(MANIFEST_CSV),
        "split_file": str(SPLIT_JSON),
        "script_sha256": None,
        "files": [],
    }
    header["script_sha256"] = sha256_of(Path(__file__))
    header.update(env_record())
    return header


def main(parent_args) -> int:
    if parent_args.child:
        # ---- child mode ---- #
        stage = parent_args.stage.upper()
        path = Path(parent_args.file)
        print("[STAGE %s][PRE] sample_id=%s path=%s"
              % (stage, parent_args.row_sample, path), flush=True)
        try:
            if stage == "A":
                child_a(path)
            elif stage == "B":
                child_b(path)
            elif stage == "C":
                child_c(path)
            elif stage == "D":
                child_d(path)
            elif stage == "E":
                child_e(path)
            elif stage == "F":
                child_f(path)
            elif stage == "G":
                child_g(path, json.loads(parent_args.row))
            else:
                raise SystemExit("unknown child stage")
            return 0
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 -- report marker then fail
            print("[STAGE %s][PYTHON-EXCEPTION] %r" % (stage, exc), flush=True)
            import traceback
            traceback.print_exc()
            return 2

    # ---- parent (orchestrator) mode ---- #
    split_map = split_map_from_file()
    print("TARGET RESOLVED", flush=True)
    print("sample_id=%s" % TARGET_SAMPLE_ID, flush=True)
    try:
        specs = build_file_specs(TARGET_SAMPLE_ID, split_map)
    except Exception as exc:  # noqa: BLE001
        print("[PARENT][FATAL] could not resolve target: %r" % (exc,), flush=True)
        raise
    target_spec = next(s for s in specs if s["sample_id"] == TARGET_SAMPLE_ID)
    if not Path(target_spec["path"]).exists():
        print("[PARENT][FATAL] target path does not exist: %s" % target_spec["path"],
              flush=True)
        raise SystemExit(3)
    print("manifest_index=%d" % target_spec["manifest_index"], flush=True)
    print("train_index=%d" % target_spec["train_index"], flush=True)
    print("path=%s" % target_spec["path"], flush=True)

    report = build_report_header()
    report["started_at"] = now_iso()

    for spec in specs:
        entry = {k: spec[k] for k in ("sample_id", "manifest_index", "train_index", "path")}
        entry["stages"] = {}
        for stage in STAGES:
            entry["stages"][stage] = None
        for stage in STAGES:
            res = run_child_stage(sys.executable, Path(__file__),
                                  stage, spec, parent_args.timeout)
            entry["stages"][stage] = res
        report["files"].append(entry)

    report["finished_at"] = now_iso()
    out_dir = REPO_ROOT / "experiments" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = "npz_isolation_report_py%d%d.json" % (sys.version_info.major,
                                                  sys.version_info.minor)
    out_path = out_dir / fname
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[PARENT][REPORT] %s" % out_path, flush=True)
    return 0


def make_parser():
    ap = argparse.ArgumentParser(
        description="Bounded subprocess-isolated NPZ decode stage probe (A-G).")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--row", default="{}")
    ap.add_argument("--row-sample", default=None,
                    help="sample_id printed in the child PRE line")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                    help="per-stage child subprocess timeout in seconds")
    return ap


if __name__ == "__main__":
    args = make_parser().parse_args()
    if args.child and args.stage:
        args.row_sample = args.row_sample or TARGET_SAMPLE_ID
        raise SystemExit(main(args))
    raise SystemExit(main(args))