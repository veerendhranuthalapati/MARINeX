"""
Phase 0.5 — dataset materialisation and validation (no training).

Writes reports under artifacts/ml_v2/ and marinex_data staging/registry paths.
Does not modify REAL_S1_V1.csv or existing checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.v2.registry import RegistryRow, write_registry_csv
from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root

EXPECTED_SOS = {
    "images.zip": "e5272875611e8b5a2a0d49972224c842",
    "masks.zip": "09c8a279603c8d7b73c6dc64f91e1106",
}
SOS_DOI = "10.5281/zenodo.15298010"
GLOBALOSD_DOI = "10.5281/zenodo.15286918"
DOWNLOADS = Path.home() / "Downloads"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def data_root() -> Path:
    env = os.environ.get("MARINEX_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / "marinex_data"


def task1_real_s1_reconcile() -> Dict[str, Any]:
    from ml.data.real import manifest_build, validate

    root = data_root()
    rows = manifest_build.build_manifest_rows()
    downloaded = [r for r in rows if r.downloaded]
    pairs = validate.validate_downloaded(rows)

    zenodo_dirs = {}
    for rec in ("8346860", "8253899", "13761290"):
        p = root / "raw" / "sentinel1" / rec
        archives = list(p.rglob("*.7z")) if p.is_dir() else []
        tiffs = list(p.rglob("*.tif")) + list(p.rglob("*.tiff")) if p.is_dir() else []
        zenodo_dirs[rec] = {
            "exists": p.is_dir(),
            "archives_n": len(archives),
            "archive_sizes_gb": [round(a.stat().st_size / 1e9, 2) for a in archives],
            "tiff_files_on_disk": len(tiffs),
        }

    dup_img_sha: Dict[str, List[str]] = defaultdict(list)
    for r in downloaded:
        if r.image_sha256:
            dup_img_sha[r.image_sha256].append(r.sample_id)
    content_dups = {k: v for k, v in dup_img_sha.items() if len(v) > 1}

    not_downloaded = len(rows) - len(downloaded)
    return {
        "manifest_rows_total": len(rows),
        "manifest_downloaded_flag_true": len(downloaded),
        "physical_pairs_validated": len(pairs),
        "valid_pairs": sum(1 for p in pairs if p.valid),
        "invalid_pairs": [asdict(p) for p in pairs if not p.valid],
        "reconciliation": (
            "3020 rows = full Zenodo catalogue in CSV; "
            f"{len(downloaded)} rows have downloaded=true (pilot --k 12 per class); "
            f"{not_downloaded} rows are metadata-only until archives are extracted."
        ),
        "zenodo_parts": zenodo_dirs,
        "duplicate_image_sha256_groups": len(content_dups),
        "part_iii_locked": {
            "zenodo": "13761290",
            "tiff_on_disk": zenodo_dirs.get("13761290", {}).get("tiff_files_on_disk", 0),
            "note": "LOCKED_TEST — archives may be present but pilot did not extract Part III tiles",
        },
    }


def _copy_if_missing(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return dest
    shutil.copy2(src, dest)
    return dest


def task2_materialise_sos(downloads: Path) -> Dict[str, Any]:
    sos_root = data_root() / "raw" / "deep_sar_sos"
    arch_dir = sos_root / "archives"
    arch_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {
        "root": str(sos_root),
        "doi": SOS_DOI,
        "materialisation_status": "IN_PROGRESS",
    }

    images_src = downloads / "images.zip"
    masks_src = downloads / "masks.zip"
    crdl = downloads / "Unconfirmed 708695.crdownload"

    for name, expected in EXPECTED_SOS.items():
        src = downloads / name
        record = {"expected_md5": expected, "present": src.is_file()}
        if src.is_file():
            record["md5"] = md5_file(src)
            record["md5_match"] = record["md5"] == expected
            record["size_bytes"] = src.stat().st_size
            dest = _copy_if_missing(src, arch_dir / name)
            record["staged_path"] = str(dest)
        out[name] = record

    out["incomplete_crdownload"] = {
        "path": str(crdl),
        "present": crdl.is_file(),
        "size_bytes": crdl.stat().st_size if crdl.is_file() else 0,
        "note": "Stale partial; complete images.zip with matching MD5 supersedes it — do not rename .crdownload",
    }
    if out["images.zip"].get("md5_match") and out["masks.zip"].get("md5_match"):
        out["archive_integrity"] = "PASS"
    else:
        out["archive_integrity"] = "FAIL_OR_INCOMPLETE"
        out["materialisation_status"] = "NOT_READY"
        return out

    extract_marker = sos_root / "extracted" / ".extract_complete.json"
    extracted: Dict[str, Any] = {}
    if extract_marker.is_file():
        extracted = json.loads(extract_marker.read_text(encoding="utf-8"))
        out["extract_skipped"] = "already_complete"
    else:
        img_out = sos_root / "extracted" / "images"
        mask_out = sos_root / "extracted" / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(arch_dir / "images.zip") as zf:
            zf.extractall(img_out)
        with zipfile.ZipFile(arch_dir / "masks.zip") as zf:
            zf.extractall(mask_out)
        extracted = {
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "images_root": str(img_out),
            "masks_root": str(mask_out),
        }
        extract_marker.parent.mkdir(parents=True, exist_ok=True)
        extract_marker.write_text(json.dumps(extracted, indent=2), encoding="utf-8")

    out["extract"] = extracted
    analysis = _analyze_sos_pairing(sos_root)
    out.update(analysis)
    out["materialisation_status"] = (
        "READY_FOR_AUDIT" if analysis.get("matched_pairs", 0) > 0 else "EXTRACTED_AUDIT_PENDING"
    )
    os.environ["DEEP_SAR_SOS_ROOT"] = str(sos_root)
    return out


def _is_real_mask_png(path: Path) -> bool:
    name = path.as_posix()
    if "__MACOSX" in name or path.name.startswith("._"):
        return False
    return path.suffix.lower() == ".png"


def _is_real_image_file(path: Path) -> bool:
    name = path.as_posix()
    if "__MACOSX" in name or path.name.startswith("._"):
        return False
    return path.suffix.lower() in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def _sample_key_from_name(name: str) -> Tuple[str, str, str]:
    """Returns (sensor, split, sample_id) e.g. sentinel, train, 984."""
    base = Path(name).name
    m = re.match(r"^(sentinel|palsar)_(\d+)\.(png|tif|tiff|jpg|jpeg)$", base, re.I)
    if not m:
        return "unknown", "unknown", base
    return m.group(1).lower(), "unknown", m.group(2)


def _analyze_sos_pairing(sos_root: Path) -> Dict[str, Any]:
    img_root = sos_root / "extracted" / "images"
    mask_root = sos_root / "extracted" / "masks"

    images: Dict[Tuple[str, str, str], Path] = {}
    masks: Dict[Tuple[str, str, str], Path] = {}

    def split_from_parts(parts: Tuple[str, ...]) -> str:
        if not parts:
            return "unknown"
        if parts[0] in {"images", "masks"} and len(parts) >= 2:
            return parts[1]
        return parts[0]

    for p in img_root.rglob("*"):
        if not p.is_file() or not _is_real_image_file(p):
            continue
        parts = p.relative_to(img_root).parts
        split = split_from_parts(parts)
        sensor, _, sid = _sample_key_from_name(p.name)
        if sensor == "unknown":
            continue
        key = (sensor, split, sid)
        images[key] = p

    for p in mask_root.rglob("*"):
        if not p.is_file() or not _is_real_mask_png(p):
            continue
        parts = p.relative_to(mask_root).parts
        split = split_from_parts(parts)
        sensor, _, sid = _sample_key_from_name(p.name)
        if sensor == "unknown":
            continue
        key = (sensor, split, sid)
        masks[key] = p

    img_keys = set(images)
    mask_keys = set(masks)
    matched = img_keys & mask_keys
    missing_masks = img_keys - mask_keys
    missing_images = mask_keys - img_keys

    sensor_img = Counter(k[0] for k in img_keys)
    sensor_mask = Counter(k[0] for k in mask_keys)
    split_img = Counter(k[1] for k in img_keys)

    dup_ids: Dict[str, int] = defaultdict(int)
    for k in img_keys:
        dup_ids[f"{k[0]}_{k[2]}"] += 1
    duplicate_sample_ids = {k: v for k, v in dup_ids.items() if v > 1}

    # Mask count discrepancy: total png entries vs unique sample ids
    raw_mask_pngs = sum(1 for p in mask_root.rglob("*.png") if p.is_file())
    macosx_mask = sum(1 for p in mask_root.rglob("*.png") if "__MACOSX" in p.as_posix() or p.name.startswith("._"))

    dim_mismatch = 0
    corrupt = 0
    mask_values: Counter[int] = Counter()
    sample_viz: List[str] = []
    try:
        import numpy as np
        from PIL import Image

        for key in sorted(matched)[:200]:
            try:
                ip = images[key]
                mp = masks[key]
                with Image.open(ip) as im:
                    idim = im.size
                    im_rgb = im.convert("RGB")
                with Image.open(mp) as m:
                    arr = np.array(m)
                    mdim = m.size
                    m_rgb = m.convert("RGB")
                    for v in np.unique(arr):
                        mask_values[int(v)] += 1
                if idim != mdim:
                    dim_mismatch += 1
                if len(sample_viz) < 3:
                    sample_viz.append(f"{key[0]}/{key[1]}/{key[2]} image={idim} mask={mdim}")
                    gallery = sos_root / "reports" / "gallery"
                    gallery.mkdir(parents=True, exist_ok=True)
                    montage = Image.new("RGB", (idim[0] * 2, idim[1]), (30, 30, 30))
                    montage.paste(im_rgb, (0, 0))
                    montage.paste(m_rgb, (idim[0], 0))
                    out_p = gallery / f"{key[0]}_{key[1]}_{key[2]}_image_mask.png"
                    montage.save(out_p)
            except Exception:
                corrupt += 1
    except ImportError:
        pass

    return {
        "image_files_indexed": len(images),
        "mask_files_indexed": len(masks),
        "matched_pairs": len(matched),
        "missing_masks": len(missing_masks),
        "missing_images": len(missing_images),
        "duplicate_sample_ids_in_index": len(duplicate_sample_ids),
        "sensor_image_counts": dict(sensor_img),
        "sensor_mask_counts": dict(sensor_mask),
        "split_image_counts": dict(split_img),
        "raw_mask_png_total_in_tree": raw_mask_pngs,
        "macosx_or_dot_underscore_mask_png": macosx_mask,
        "mask_count_discrepancy_explanation": (
            "Zenodo masks.zip contains train/val PNGs for sentinel_* and palsar_* plus "
            "__MACOSX/.DS_Store sidecars; indexed real masks exclude sidecars. "
            "Multiple splits can reference the same numeric id across sensors — pair by (sensor,split,id)."
        ),
        "dim_mismatch_sampled": dim_mismatch,
        "corrupt_sampled": corrupt,
        "mask_unique_values_sampled": dict(mask_values),
        "pairing_examples": sample_viz,
    }


def task3_globalosd_catalogue(downloads: Path) -> Dict[str, Any]:
    cat_root = data_root() / "raw" / "globalosd_sar" / "catalogue"
    cat_root.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {
        "root": str(cat_root),
        "doi": GLOBALOSD_DOI,
        "raster_images_present": False,
        "materialisation_status": "CATALOGUE_ONLY",
    }

    for prefix in ("positives", "negatives"):
        copied = []
        for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx"):
            src = downloads / f"{prefix}{ext}"
            if src.is_file():
                dest = cat_root / f"{prefix}{ext}"
                if not dest.is_file():
                    shutil.copy2(src, dest)
                copied.append(ext)
        out[f"{prefix}_components"] = copied

    try:
        import shapefile  # pyshp

        for prefix in ("positives", "negatives"):
            shp = cat_root / f"{prefix}.shp"
            if not shp.is_file():
                out[f"{prefix}_features"] = "MISSING"
                continue
            r = shapefile.Reader(str(shp))
            out[f"{prefix}_feature_count"] = len(r)
            out[f"{prefix}_fields"] = [f[0] for f in r.fields[1:]]
            out[f"{prefix}_shape_type"] = r.shapeType
            rec = r.record(0)
            out[f"{prefix}_sample_record_0"] = list(rec)[:12]
            out[f"{prefix}_crs_prj"] = (cat_root / f"{prefix}.prj").read_text(encoding="utf-8", errors="replace")[:200]
    except Exception as e:
        out["shapefile_error"] = str(e)
        for prefix in ("positives", "negatives"):
            shx = cat_root / f"{prefix}.shx"
            if shx.is_file():
                out[f"{prefix}_feature_count_approx"] = max(0, shx.stat().st_size // 8)

    os.environ["GLOBALOSD_SAR_ROOT"] = str(data_root() / "raw" / "globalosd_sar")
    return out


def task_registry(sos: Dict, gos: Dict) -> Path:
    ensure_v2_staging_layout()
    rows: List[RegistryRow] = []
    rows.append(
        RegistryRow(
            dataset_name="REAL_S1_V1",
            source_url="https://zenodo.org",
            doi="10.5281/zenodo.8346860;8253899;13761290",
            licence="Zenodo record licence",
            original_file="data/manifests/REAL_S1_V1.csv",
            scene_id="(catalogue)",
            patch_id="",
            acquisition_time="",
            geographic_location="",
            sensor="Sentinel-1",
            polarisation="VV+VH (spec)",
            input_units="sigma0 dB (spec)",
            spatial_resolution_m="2048 tile product",
            image_dimensions="2048x2048",
            ground_truth_type="segmentation_masks",
            annotation_provenance="SOURCE_PUBLISHED",
            annotation_confidence="per Zenodo",
            original_split="group-aware + locked Part III",
            internal_split="UNCHANGED",
            sha256="",
            notes=f"pilot pairs on disk per reconcile; full 3020-row manifest",
        )
    )
    rows.append(
        RegistryRow(
            dataset_name="Refined_Deep_SAR_SOS",
            source_url="https://zenodo.org/records/15298010",
            doi=SOS_DOI,
            licence="Zenodo",
            original_file="images.zip;masks.zip",
            scene_id="",
            patch_id="",
            acquisition_time="",
            geographic_location="",
            sensor="Sentinel-1;PALSAR",
            polarisation="mixed",
            input_units="NOT_VERIFIED",
            spatial_resolution_m="NOT_VERIFIED",
            image_dimensions="NOT_VERIFIED",
            ground_truth_type="PNG masks",
            annotation_provenance="SOURCE_PUBLISHED",
            annotation_confidence="",
            original_split="train/val in archive",
            internal_split="STAGING",
            sha256=EXPECTED_SOS.get("images.zip", ""),
            notes=json.dumps(
                {
                    "matched_pairs": sos.get("matched_pairs"),
                    "status": sos.get("materialisation_status"),
                }
            )[:500],
        )
    )
    rows.append(
        RegistryRow(
            dataset_name="GlobalOSD_SAR",
            source_url="https://doi.org/10.5281/zenodo.15286918",
            doi=GLOBALOSD_DOI,
            licence="Zenodo",
            original_file="positives/negatives shapefiles",
            scene_id="",
            patch_id="",
            acquisition_time="",
            geographic_location="vector catalogue",
            sensor="Sentinel-1 (metadata)",
            polarisation="",
            input_units="N/A",
            spatial_resolution_m="N/A",
            image_dimensions="N/A",
            ground_truth_type="patch/vector labels — not raster masks",
            annotation_provenance="SOURCE_PUBLISHED",
            annotation_confidence="",
            original_split="",
            internal_split="CATALOGUE_ONLY",
            sha256="",
            notes="Raster SAR images NOT materialised on host unless separately downloaded",
        )
    )
    p = v2_staging_root() / "registry" / "dataset_sources_phase05.csv"
    write_registry_csv(p, rows)
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloads", type=Path, default=DOWNLOADS)
    args = ap.parse_args()

    art = ROOT / "artifacts" / "ml_v2"
    art.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    report: Dict[str, Any] = {
        "phase": "0.5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_disabled": True,
        "task1_real_s1": task1_real_s1_reconcile(),
        "task2_sos": task2_materialise_sos(args.downloads),
        "task3_globalosd": task3_globalosd_catalogue(args.downloads),
    }
    reg_path = task_registry(report["task2_sos"], report["task3_globalosd"])
    report["task4_registry_csv"] = str(reg_path)

    staging = v2_staging_root() / "reports" / f"PHASE05_MATERIALISE_{ts}.json"
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.write_text(json.dumps(report, indent=2), encoding="utf-8")
    art_json = art / "PHASE05_MATERIALISE.json"
    art_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # GO/NO-GO
    t1 = report["task1_real_s1"]
    sos = report["task2_sos"]
    gos = report["task3_globalosd"]
    sos_pairs = sos.get("matched_pairs", 0)
    go = (
        t1["valid_pairs"] == 36
        and t1["manifest_downloaded_flag_true"] == 36
        and sos.get("archive_integrity") == "PASS"
        and sos_pairs >= 8000
    )
    report["go_no_go"] = {
        "next_phase_dataset_prep": "GO" if go else "NO-GO",
        "blockers": [],
    }
    if sos.get("archive_integrity") != "PASS":
        report["go_no_go"]["blockers"].append("SOS archives missing or MD5 mismatch")
    if gos.get("raster_images_present") is False:
        report["go_no_go"]["blockers"].append("GlobalOSD rasters not on disk (catalogue only)")
    report["go_no_go"]["blockers"].append("ASF GRD staging incomplete (see ASF_DOWNLOAD3 report)")
    report["go_no_go"]["blockers"].append("OSCAR Harmony subset failing — use PO.DAAC fallback")
    if sos_pairs < 8000:
        report["go_no_go"]["blockers"].append("SOS pairing incomplete")
    report["go_no_go"]["next_phase_dataset_prep"] = (
        "GO"
        if (t1["valid_pairs"] == 36 and sos_pairs >= 8000 and sos.get("archive_integrity") == "PASS")
        else "NO-GO"
    )
    report["go_no_go"]["combined_training_pipeline"] = "NO-GO"

    art_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = art / "PHASE05_MATERIALISE.md"
    md.write_text(_render_md(report), encoding="utf-8")
    print(md)
    return 0


def _render_md(r: Dict[str, Any]) -> str:
    t1 = r["task1_real_s1"]
    sos = r["task2_sos"]
    gos = r["task3_globalosd"]
    gng = r["go_no_go"]
    lines = [
        "# Phase 0.5 materialisation",
        "",
        f"**GO/NO-GO (dataset prep):** {gng['next_phase_dataset_prep']}",
        "",
        "## Task 1 — REAL_S1_V1 reconciliation",
        "",
        f"- Manifest rows: **{t1['manifest_rows_total']}**",
        f"- `downloaded=true`: **{t1['manifest_downloaded_flag_true']}**",
        f"- Valid physical pairs: **{t1['valid_pairs']}**",
        f"- {t1['reconciliation']}",
        "",
        "## Task 2 — Deep-SAR SOS",
        "",
        f"- Archive integrity: **{sos.get('archive_integrity')}**",
        f"- Matched image-mask pairs: **{sos.get('matched_pairs', 'N/A')}**",
        f"- Sensors (images): `{sos.get('sensor_image_counts')}`",
        f"- Mask discrepancy: {sos.get('mask_count_discrepancy_explanation', '')[:200]}...",
        "",
        "## Task 3 — GlobalOSD",
        "",
        f"- Features positives: **{gos.get('positives_feature_count', gos.get('positives_feature_count_approx', 'N/A'))}**",
        f"- Features negatives: **{gos.get('negatives_feature_count', gos.get('negatives_feature_count_approx', 'N/A'))}**",
        f"- Raster images: **{gos.get('raster_images_present')}**",
        "",
        "## Blockers",
        "",
    ]
    for b in gng.get("blockers", []):
        lines.append(f"- {b}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
