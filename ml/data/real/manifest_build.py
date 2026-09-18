"""
Build the REAL_S1_V1 manifest: one row per archive member (image) of the three
Zenodo Sentinel-1 oil-spill records, augmented with real download/verification
fields for everything that has actually been fetched.

Design rules
------------
* Works OFFLINE from caches written by scripts/fetch_real_s1.py
  ($MARINEX_DATA_ROOT/manifests/zenodo/zenodo_records.json + *.members.json).
* Fields that require a local file (sha256, dims, ranges, mask stats) are set to
  null (not fabricated) unless the file was actually downloaded.
* Every member gets a stable sample_id, class, parent_scene_id and split slot.
* Part III (locked test) rows are emitted with split=LOCKED_TEST.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import storage, zenodo

CSV_COLUMNS = [
    "sample_id", "class", "source_record", "source_doi", "archive",
    "archive_member", "member_index", "dataset_split", "parent_scene_id",
    "downloaded", "image_rel_path", "image_abs_path", "image_sha256",
    "image_size_bytes", "mask_rel_path", "mask_sha256", "width", "height",
    "channels", "dtype", "val_min", "val_max", "val_mean", "has_nan", "has_inf",
    "georeferenced", "crs", "positive_pixels", "positive_fraction",
    "validation_status", "exclusion_reason", "archive_md5", "archive_size_bytes",
]

# record id -> ((images role, mask role), class)
_RECORD_ROLES = {
    "8346860": (("images_oil", "masks_oil"), "oil"),
    "8253899": (("images_no_oil", "masks_no_oil"), "no_oil"),
}
_LOOKALIKE = ("8253899", "images_lookalike", "masks_lookalike", "lookalike")
_TEST = ("13761290", ("images_test", "masks_test"), None)  # Part III class from folder

_MEMBER_CLASS_OVERRIDE = {
    "13761290": {"oil": "oil", "no oil": "no_oil", "lookalike": "lookalike"},
}


@dataclass
class ManifestRow:
    sample_id: str
    klass: str
    source_record: str
    source_doi: str
    archive: str
    archive_member: str
    member_index: int
    dataset_split: str
    parent_scene_id: str
    downloaded: bool = False
    image_rel_path: Optional[str] = None
    image_abs_path: Optional[str] = None
    image_sha256: Optional[str] = None
    image_size_bytes: Optional[int] = None
    mask_rel_path: Optional[str] = None
    mask_sha256: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = None
    dtype: Optional[str] = None
    val_min: Optional[float] = None
    val_max: Optional[float] = None
    val_mean: Optional[float] = None
    has_nan: Optional[bool] = None
    has_inf: Optional[bool] = None
    georeferenced: Optional[bool] = None
    crs: Optional[str] = None
    positive_pixels: Optional[int] = None
    positive_fraction: Optional[float] = None
    validation_status: str = "not_downloaded"
    exclusion_reason: str = ""
    archive_md5: Optional[str] = None
    archive_size_bytes: Optional[int] = None


def _members_for(records: Dict[str, Dict[str, Any]], rec_id: str, role: str,
                 members_dir: Path) -> List[str]:
    """Return cached archive member names or raise a helpful error."""
    files = records[rec_id]["files"]
    match = [f for f in files if zenodo.S1_ROLE_PATTERNS[role].casefold() in f["key"].casefold()]
    if not match:
        raise RuntimeError(
            "no Zenodo file in record %s matches role %r. Run scripts/fetch_real_s1.py "
            "first (it will download nothing heavy for `--list-only`)." % (rec_id, role))
    f = match[0]
    cache = members_dir / (f["key"] + ".members.json")
    if not cache.exists():
        raise FileNotFoundError(
            "member listing cache missing: %s\nRun scripts/fetch_real_s1.py --list-only "
            "to populate it (metadata-only, no image download)." % cache)
    return json.loads(cache.read_text(encoding="utf-8"))


def _class_from_folder(member: str, record: str) -> str:
    parts = Path(member).parts
    folder = next((p for p in parts if p.casefold() != "images"), "").casefold()
    return _MEMBER_CLASS_OVERRIDE[record].get(folder, "unknown")


def build_manifest_rows(out_csv: Optional[Path] = None) -> List[ManifestRow]:
    root = storage.data_root()
    meta = root / "manifests" / "zenodo"
    if not (meta / "zenodo_records.json").exists():
        raise FileNotFoundError(
            "Zenodo record cache not found at %s.\nRun scripts/fetch_real_s1.py to "
            "populate it (metadata only)." % (meta / "zenodo_records.json"))
    records = json.loads((meta / "zenodo_records.json").read_text(encoding="utf-8"))

    raw_root = root / "raw" / "sentinel1"
    rows: List[ManifestRow] = []

    # ---- Part I (oil) + Part II (no_oil, lookalike) ---------------------
    jobs: List[tuple] = []
    for rec_id, (roles, klass) in _RECORD_ROLES.items():
        jobs.append((rec_id, roles[0], roles[1], klass))
    jobs.append(_LOOKALIKE)

    for rec_id, images_role, masks_role, klass in jobs:
        rec = records[rec_id]
        doi = "10.5281/zenodo.%s" % rec_id
        img_file = next(f for f in rec["files"]
                        if zenodo.S1_ROLE_PATTERNS[images_role].casefold() in f["key"].casefold())
        mask_file = next(f for f in rec["files"]
                         if zenodo.S1_ROLE_PATTERNS[masks_role].casefold() in f["key"].casefold())
        members = _members_for(records, rec_id, images_role, meta)
        mask_members = _members_for(records, rec_id, masks_role, meta)
        mask_tifs = [m for m in mask_members if m.casefold().endswith(".tif")]
        mask_by_stem = {Path(m).stem: m for m in mask_tifs}
        tifs = [m for m in members if m.casefold().endswith(".tif")]
        for idx, member in enumerate(tifs):
            stem = Path(member).name
            sid = "R%s_%s_%s" % (rec_id, klass, stem)
            img_dir = raw_root / rec_id / ("images_%s" % klass.replace("_", ""))
            img_local = img_dir / member
            mask_member = mask_by_stem.get(Path(member).stem)
            mask_dir = raw_root / rec_id / ("masks_%s" % klass.replace("_", ""))
            mask_local = (mask_dir / mask_member) if mask_member else (mask_dir / member)
            row = ManifestRow(
                sample_id=sid, klass=klass, source_record=rec_id, source_doi=doi,
                archive=img_file["key"], archive_member=member, member_index=idx,
                dataset_split="TODO", parent_scene_id="parent:" + sid,
                archive_md5=img_file["md5"], archive_size_bytes=img_file["size"],
            )
            fill_local_fields(row, img_local, mask_local)
            rows.append(row)

    # ---- Part III (LOCKED test) -----------------------------------------
    # The Part III archive is 450 images (Images/<Class>/<id>.tif) + 450
    # ground-truth masks (Mask/<Class>/<id>_segmentation.tif). We emit ONE row
    # per IMAGE only (never per mask), from the Images/ subtree.
    rec_id = "13761290"
    rec = records[rec_id]
    doi = "10.5281/zenodo.%s" % rec_id
    img_file = next(f for f in rec["files"]
                    if zenodo.S1_ROLE_PATTERNS["images_test"].casefold() in f["key"].casefold())
    members = _members_for(records, rec_id, "images_test", meta)
    img_tifs = [m for m in members if m.casefold().endswith(".tif")
                and m.casefold().replace("\\", "/").startswith("images/")]
    img_tifs.sort()
    for idx, member in enumerate(img_tifs):
        klass = _class_from_folder(member, rec_id)
        stem = Path(member).name
        sid = "R%s_%s_%s" % (rec_id, klass, stem)
        row = ManifestRow(
            sample_id=sid, klass=klass, source_record=rec_id, source_doi=doi,
            archive=img_file["key"], archive_member=member, member_index=idx,
            dataset_split="LOCKED_TEST", parent_scene_id="parent:" + sid,
            archive_md5=img_file["md5"], archive_size_bytes=img_file["size"],
            validation_status="locked_not_downloaded",
        )
        rows.append(row)

    if out_csv is not None:
        out_csv.write_text(_rows_to_csv(rows), encoding="utf-8")
    return rows


def fill_local_fields(row: ManifestRow, img_local: Path, mask_local: Path) -> None:
    """Populate computed fields from local files when they exist."""
    if not img_local.exists():
        row.validation_status = "not_downloaded"
        return
    try:
        from . import verify
        inf = verify.profile_tiff(img_local)
        row.downloaded = True
        row.image_rel_path = img_local.relative_to(storage.data_root()).as_posix()
        row.image_abs_path = str(img_local)
        row.image_sha256 = verify.sha256_file(img_local)
        row.image_size_bytes = img_local.stat().st_size
        row.width = inf.get("width")
        row.height = inf.get("height")
        row.channels = inf.get("channels")
        row.dtype = inf.get("dtype")
        row.val_min = inf.get("min")
        row.val_max = inf.get("max")
        row.val_mean = inf.get("mean")
        row.has_nan = inf.get("has_nan")
        row.has_inf = inf.get("has_inf")
        row.georeferenced = inf.get("georeferenced")
        row.crs = inf.get("crs")
    except Exception as exc:  # noqa: BLE001
        row.validation_status = "image_load_error:%s" % exc
        return
    if mask_local.exists():
        try:
            ms = verify.profile_mask(mask_local)
            row.mask_rel_path = mask_local.relative_to(storage.data_root()).as_posix()
            row.mask_sha256 = verify.sha256_file(mask_local)
            row.positive_pixels = ms.get("positive_pixels")
            row.positive_fraction = ms.get("positive_fraction")
            row.validation_status = "verified"
        except Exception as exc:  # noqa: BLE001
            row.validation_status = "mask_load_error:%s" % exc
    else:
        row.validation_status = "image_downloaded_mask_missing"


def _rows_to_csv(rows: List[ManifestRow]) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        d = asdict(r)
        d["class"] = d.pop("klass")
        d["dataset_split"] = d.pop("dataset_split")
        w.writerow(d)
    return buf.getvalue()


def load_manifest_rows(csv_path: Path) -> List[Dict[str, Any]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


if __name__ == "__main__":
    rows = build_manifest_rows()
    print("built %d rows" % len(rows))
    from collections import Counter
    print(Counter((r.klass, r.validation_status) for r in rows))