"""
MARINeX REAL_S1_V1 acquisition.

Downloads INTO $MARINEX_DATA_ROOT (OUTSIDE git), using URLs returned by the
Zenodo API (never invented). Three phases:

  --list-only : fetch record metadata + 7z member listings only (no image/mask
                bytes). Enough for the manifest / split / leakage tooling.
  masks       : the three mask archives in full (~7 MB total) so the ENTIRE
                ground-truth corpus (1200 oil / 685 no-oil / 685 lookalike) is
                verified; archive md5 checked against Zenodo.
  images      : a deterministic pilot of the first K members of each
                single-class image archive via range-based 7z subset extraction
                (full archives are 22.9-40.7 GB; the dev host has <12 GB free).

Writes $MARINEX_DATA_ROOT/manifests/acquisition_fence.json with what was
actually transferred (bytes / range requests / checks).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import storage, zenodo

ROLE_JOBS = [
    # (record_id, images_role, masks_role, local tag)
    ("8346860", "images_oil", "masks_oil", "oil"),
    ("8253899", "images_no_oil", "masks_no_oil", "no_oil"),
    ("8253899", "images_lookalike", "masks_lookalike", "lookalike"),
]

_GIB = 1024 ** 3


def _available_bytes() -> int:
    import shutil
    try:
        return shutil.disk_usage(storage.data_root())[2]
    except Exception:  # noqa: BLE001
        return -1


def run(args: argparse.Namespace) -> int:
    root = storage.ensure_layout()
    meta = root / "manifests" / "zenodo"
    meta.mkdir(parents=True, exist_ok=True)

    print("[1/4] fetch Zenodo record metadata (API)", flush=True)
    records = {}
    for rec_id in zenodo.REAL_S1_RECORDS:
        rec = zenodo.fetch_record(rec_id)
        records[rec_id] = {
            "record_id": rec.record_id, "doi": rec.doi, "title": rec.title,
            "publication_date": rec.publication_date,
            "role": zenodo.REAL_S1_RECORDS[rec_id]["role"],
            "files": [{"key": f.key, "size": f.size, "md5": f.md5,
                       "download_url": f.download_url} for f in rec.files],
        }
        print("   record %s -> %d files" % (rec_id, len(rec.files)), flush=True)
    (meta / "zenodo_records.json").write_text(json.dumps(records, indent=2),
                                              encoding="utf-8")

    print("[2/4] enumerate 7z members via HTTP Range (metadata only)", flush=True)
    for rec_id, img_role, mask_role, tag in ROLE_JOBS:
        for role in (img_role, mask_role):
            files = records[rec_id]["files"]
            matches = [f for f in files if zenodo.S1_ROLE_PATTERNS[role].casefold() in f["key"].casefold()]
            f = matches[0]
            cache = meta / (f["key"] + ".members.json")
            if cache.exists():
                print("   %s / %s : cached (%d members)" % (
                    rec_id, role, len(json.loads(cache.read_text(encoding="utf-8")))), flush=True)
                continue
            members = zenodo.remote_members(f["download_url"], f["size"])
            cache.write_text(json.dumps(members, indent=1), encoding="utf-8")
            n_tif = sum(1 for m in members if m.casefold().endswith(".tif"))
            print("   %s / %s : %d members (%d tif)" % (rec_id, role, len(members), n_tif), flush=True)
    role = "images_test"
    files = records["13761290"]["files"]
    f = [f for f in files if zenodo.S1_ROLE_PATTERNS[role].casefold() in f["key"].casefold()][0]
    cache = meta / (f["key"] + ".members.json")
    if not cache.exists():
        members = zenodo.remote_members(f["download_url"], f["size"])
        cache.write_text(json.dumps(members, indent=1), encoding="utf-8")
        print("   %s / images_test : %d members" % ("13761290", len(members)), flush=True)
    else:
        print("   %s / images_test : cached (%d members)" % (
            "13761290", len(json.loads(cache.read_text(encoding="utf-8")))), flush=True)

    if args.list_only:
        (root / "manifests" / "acquisition_fence.json").write_text(
            json.dumps({"mode": "list_only", "finished": time.time()}), encoding="utf-8")
        print("[done] list-only; no data bytes transferred.", flush=True)
        return 0

    fence: dict = {"steps": [], "started": time.time()}

    # Deterministic pilot target: the first K image members of each class
    # image archive (archive-order), shared by the mask + image phases so the
    # extracted mask set is exactly the pilot-image mask set.
    pilot_by_tag: dict = {}
    for rec_id, img_role, _m_role, tag in ROLE_JOBS:
        imgf = [f for f in records[rec_id]["files"]
                if zenodo.S1_ROLE_PATTERNS[img_role].casefold() in f["key"].casefold()][0]
        members = json.loads((meta / (imgf["key"] + ".members.json")).read_text(encoding="utf-8"))
        tifs = [m for m in members if m.casefold().endswith(".tif")]
        pilot_by_tag[tag] = tifs[:args.k]

    if not args.skip_masks:
        print("[3/4] download (if missing) + subset-extract pilot masks (K=%d/class)" % args.k, flush=True)
        for rec_id, img_role, mask_role, tag in ROLE_JOBS:
            masks = [f for f in records[rec_id]["files"]
                     if zenodo.S1_ROLE_PATTERNS[mask_role].casefold() in f["key"].casefold()]
            f = masks[0]
            dest = root / "raw" / "sentinel1" / rec_id / f["key"]
            out = root / "raw" / "sentinel1" / rec_id / ("masks_%s" % tag.replace("_", ""))
            out.mkdir(parents=True, exist_ok=True)
            got = None
            if not dest.exists():
                print("   mask %s (%s) %.2f MB" % (tag, f["key"], f["size"] / 1e6), flush=True)
                t0 = time.time()
                zenodo.download(f["download_url"], dest)
                dt = time.time() - t0
                got = zenodo.md5_file(dest)
                md5_ok = got == f["md5"]
                fence["steps"].append({
                    "step": "download_mask_%s" % tag, "file": f["key"],
                    "bytes": dest.stat().st_size,
                    "seconds": round(dt, 1), "md5_ok": md5_ok,
                    "md5_expected": f["md5"], "md5_computed": got})
                print("      md5_ok=%s (%s)" % (md5_ok, got), flush=True)
                if not md5_ok:
                    raise SystemExit(
                        "MD5 mismatch for mask archive %s (%s): expected %s got %s"
                        % (tag, f["key"], f["md5"], got))
            else:
                got = zenodo.md5_file(dest)
                md5_ok = got == f["md5"]
                fence["steps"].append({
                    "step": "recheck_mask_%s" % tag, "file": f["key"],
                    "bytes": dest.stat().st_size, "seconds": 0.0,
                    "md5_ok": md5_ok,
                    "md5_expected": f["md5"], "md5_computed": got})
                print("   mask %s archive present, md5_ok=%s" % (tag, md5_ok), flush=True)
                if not md5_ok:
                    raise SystemExit(
                        "MD5 mismatch for existing mask archive %s (%s): expected %s got %s"
                        % (tag, f["key"], f["md5"], got))
            if dest.stat().st_size != f["size"]:
                raise SystemExit(
                    "size mismatch for mask archive %s (%s): expected %d got %d"
                    % (tag, f["key"], f["size"], dest.stat().st_size))
            if zenodo.HAS_PY7ZR:
                import py7zr
                with py7zr.SevenZipFile(str(dest)) as arc:
                    if not arc.test():
                        raise SystemExit("7z integrity test failed for %s" % dest)

            pilot_stems = [Path(m).stem for m in pilot_by_tag[tag]]
            mask_members = json.loads((meta / (f["key"] + ".members.json")).read_text(encoding="utf-8"))
            mask_tifs = [m for m in mask_members if m.casefold().endswith(".tif")]
            want = [m for m in mask_tifs if Path(m).stem in set(pilot_stems)]
            missing = [s for s in pilot_stems if s not in {Path(m).stem for m in mask_tifs}]
            have_stems = {Path(m).stem for m in out.rglob("*.tif")}
            todo = [m for m in want if Path(m).stem not in have_stems]
            print("   %s: %d pilot masks to match, already have %d, extracting %d (missing in archive: %s)"
                  % (tag, len(pilot_stems), len(have_stems & set(pilot_stems)), len(todo),
                     sorted(missing) if missing else "none"), flush=True)
            if todo:
                t0 = time.time()
                stats = zenodo.extract_subset(f["download_url"], f["size"], todo, out)
                fence["steps"].append({
                    "step": "extract_masks_%s" % tag, "file": f["key"],
                    "members": stats.members, "transferred_bytes": stats.transferred_bytes,
                    "range_requests": stats.range_requests, "seconds": round(time.time() - t0, 1)})
                print("      extracted %d, transferred %.2f MiB, %d range reqs"
                      % (stats.members, stats.transferred_bytes / 1e6, stats.range_requests),
                      flush=True)
            else:
                print("      pilot masks already extracted (%d)" % len(have_stems & set(pilot_stems)), flush=True)

    if not args.skip_images:
        print("[4/4] subset-extract pilot images (first %d per class)" % args.k, flush=True)
        free = _available_bytes()
        if free >= 0:
            print("   available disk: %.2f GiB" % (free / _GIB), flush=True)
            est_gib = (args.k * 3 + 1) * 0.05  # ~50 MB per extracted TIFF, 3 classes
            if free < est_gib * _GIB:
                print("   ABORT: estimated pilot need %.2f GiB > available %.2f GiB"
                      % (est_gib, free / _GIB), flush=True)
                return 2
        for rec_id, img_role, _m_role, tag in ROLE_JOBS:
            imgs = [f for f in records[rec_id]["files"]
                    if zenodo.S1_ROLE_PATTERNS[img_role].casefold() in f["key"].casefold()]
            f = imgs[0]
            out = root / "raw" / "sentinel1" / rec_id / ("images_%s" % tag.replace("_", ""))
            out.mkdir(parents=True, exist_ok=True)
            have = len([m for m in pilot_by_tag[tag] if (out / m).exists()])
            if have >= len(pilot_by_tag[tag]):
                print("   %s pilot complete (%d files)" % (tag, have), flush=True)
                continue
            want = [m for m in pilot_by_tag[tag] if not (out / m).exists()]
            print("   %s: subset-extract %d members from %s (%.1f GiB archive)"
                  % (tag, len(want), f["key"], f["size"] / _GIB), flush=True)
            t0 = time.time()
            stats = zenodo.extract_subset(f["download_url"], f["size"], want, out)
            fence["steps"].append({
                "step": "extract_images_%s" % tag, "file": f["key"],
                "members": stats.members, "transferred_bytes": stats.transferred_bytes,
                "range_requests": stats.range_requests,
                "seconds": round(time.time() - t0, 1)})
            print("      extracted %d, transferred %.1f MiB, %d range reqs"
                  % (stats.members, stats.transferred_bytes / 1e6, stats.range_requests),
                  flush=True)

    fence["finished"] = time.time()
    (root / "manifests" / "acquisition_fence.json").write_text(
        json.dumps(fence, indent=2), encoding="utf-8")
    print("acquisition fence: %s" % (root / "manifests" / "acquisition_fence.json"),
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12, help="pilot images per class")
    ap.add_argument("--list-only", action="store_true",
                    help="metadata + member listings only; no image/mask bytes")
    ap.add_argument("--skip-masks", action="store_true")
    ap.add_argument("--skip-images", action="store_true")
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())