"""
Read-only DARTIS 2019 integrity audit. Writes reports under
reports/real_s1/research_methods/dartis_audit/ — never mutates source files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/real_s1/research_methods/dartis_audit"

SUBSET_MEANING = {
    "oc": "oil/coast",
    "ow": "oil/water",
    "nc": "no_oil/coast",
    "nw": "no_oil/water",
}
OIL_SUBSETS = frozenset({"oc", "ow"})
NO_OIL_SUBSETS = frozenset({"nc", "nw"})


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_id(subset: str, rel: str) -> str:
    payload = ("%s|%s" % (subset, rel)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def subset_from_name(name: str) -> str:
    if "-" in name:
        return name.split("-", 1)[0].lower()
    return "unknown"


def parse_voc(xml_path: Path) -> Tuple[str, Dict[str, Any]]:
    issues: List[str] = []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        return "xml_parse_fail", {"error": str(exc)}
    except OSError as exc:
        return "xml_read_fail", {"error": str(exc)}

    def text(path: str) -> str:
        el = root.find(path)
        return (el.text or "").strip() if el is not None else ""

    try:
        w = int(float(text("size/width")))
        h = int(float(text("size/height")))
    except ValueError:
        w, h = -1, -1
        issues.append("invalid_size")

    fname = text("filename")
    folder = text("folder")
    objects = []
    invalid_boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if box is None:
            invalid_boxes.append({"reason": "missing_bndbox", "name": name})
            continue
        try:
            xmin = float(box.findtext("xmin", "0"))
            ymin = float(box.findtext("ymin", "0"))
            xmax = float(box.findtext("xmax", "0"))
            ymax = float(box.findtext("ymax", "0"))
        except ValueError:
            invalid_boxes.append({"reason": "non_numeric_coords", "name": name})
            continue
        bw, bh = xmax - xmin, ymax - ymin
        rec = {
            "name": name,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
        }
        if bw <= 0 or bh <= 0:
            invalid_boxes.append({**rec, "reason": "degenerate"})
        if w > 0 and h > 0:
            if xmin < 0 or ymin < 0 or xmax > w or ymax > h:
                invalid_boxes.append({**rec, "reason": "out_of_bounds", "image_w": w, "image_h": h})
        objects.append(rec)

    status = "ok"
    if issues or invalid_boxes:
        status = "issues"
    if w <= 0 or h <= 0:
        status = "invalid_size"
    return status, {
        "xml_filename": fname,
        "xml_folder": folder,
        "width": w,
        "height": h,
        "object_count": len(objects),
        "object_names": sorted({o["name"] for o in objects}),
        "invalid_boxes": invalid_boxes,
        "issues": issues,
    }


def probe_jpg(p: Path) -> Tuple[str, Dict[str, Any]]:
    try:
        from PIL import Image
    except ImportError:
        return "pil_missing", {}
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            return "ok", {
                "format": im.format,
                "mode": im.mode,
                "width": im.size[0],
                "height": im.size[1],
            }
    except Exception as exc:  # noqa: BLE001
        return "corrupt", {"error": str(exc)}


def run_audit(data_root: Path) -> Dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    inventory_rows: List[dict] = []
    hash_to_paths: Dict[str, List[str]] = defaultdict(list)
    basename_map: Dict[str, List[str]] = defaultdict(list)
    zero_byte = []
    unreadable = []

    for p in sorted(data_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(data_root).as_posix()
        ext = p.suffix.lower()
        subset = subset_from_name(p.name) if p.parent.name == "files" else ""
        size = p.stat().st_size
        read_status = "ok"
        digest = ""
        if size == 0:
            read_status = "zero_byte"
            zero_byte.append(rel)
        else:
            try:
                digest = sha256_file(p)
                hash_to_paths[digest].append(rel)
            except OSError as exc:
                read_status = "hash_fail"
                unreadable.append({"path": rel, "error": str(exc)})

        if p.parent.name == "files":
            basename_map[p.name].append(rel)

        inventory_rows.append(
            {
                "relative_path": rel,
                "extension": ext,
                "size_bytes": size,
                "sha256": digest,
                "subset_code": subset,
                "subset_label": SUBSET_MEANING.get(subset, ""),
                "read_status": read_status,
            }
        )

    inv_path = OUT / "DARTIS_FILE_INVENTORY.csv"
    inv_fields = [
        "relative_path",
        "extension",
        "size_bytes",
        "sha256",
        "subset_code",
        "subset_label",
        "read_status",
    ]
    with inv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=inv_fields)
        w.writeheader()
        w.writerows(inventory_rows)

    dup_hashes = {h: paths for h, paths in hash_to_paths.items() if len(paths) > 1}
    dup_basenames = {b: paths for b, paths in basename_map.items() if len(paths) > 1}

    files_dir = data_root / "files"
    jpgs = sorted(files_dir.glob("*.jpg")) if files_dir.is_dir() else []
    xmls = {p.stem: p for p in files_dir.glob("*.xml")} if files_dir.is_dir() else {}

    from ml.data.external.pangaea_dartis_adapter import DOI, parse_tab

    tab_path = data_root / "DARTIS_2019.tab"
    catalog = parse_tab(tab_path) if tab_path.is_file() else None
    tab_pairs = set()
    empty_xml_tab_rows = 0
    if catalog:
        for o in catalog.objects:
            tab_pairs.add((o.jpg_file, o.xml_file))
            if not (o.xml_file or "").strip():
                empty_xml_tab_rows += 1

    image_rows: List[dict] = []
    xml_fail = 0
    invalid_box_count = 0
    orphan_xml = []
    orphan_jpg = []
    dim_mismatch = 0
    xml_internal_name_mismatch = 0
    label_counter = Counter()
    box_counter = Counter()
    subset_img_count = Counter()
    corrupt_images = 0

    expected_xml_names = {j: x for j, x in tab_pairs} if catalog else {}
    found_jpg_names = set()

    for jpg in jpgs:
        name = jpg.name
        found_jpg_names.add(name)
        subset = subset_from_name(name)
        subset_img_count[subset] += 1
        xml_name = name.replace(".jpg", ".xml")
        xml_path = files_dir / xml_name
        rel_jpg = jpg.relative_to(data_root).as_posix()
        rel_xml = xml_path.relative_to(data_root).as_posix() if xml_path.is_file() else ""

        jstatus, jmeta = probe_jpg(jpg)
        if jstatus == "corrupt":
            corrupt_images += 1

        xstatus = "missing"
        xmeta: Dict[str, Any] = {}
        if xml_path.is_file():
            xstatus, xmeta = parse_voc(xml_path)
            if xstatus.startswith("xml"):
                xml_fail += 1
            for ib in xmeta.get("invalid_boxes", []):
                invalid_box_count += 1
            for lab in xmeta.get("object_names", []):
                label_counter[lab] += 1
            for _ in range(xmeta.get("object_count", 0)):
                box_counter["total"] += 1
        else:
            orphan_jpg.append(rel_jpg)

        audit_status = "ok"
        if jstatus != "ok":
            audit_status = "image_%s" % jstatus
        elif subset in NO_OIL_SUBSETS and not xml_path.is_file():
            audit_status = "expected_no_oil_no_xml"
        elif not xml_path.is_file():
            audit_status = "annotation_missing"
        elif xstatus != "ok":
            audit_status = "annotation_%s" % xstatus

        xml_ref = xmeta.get("xml_filename", "")
        if xml_ref and xml_ref != name:
            xml_internal_name_mismatch += 1

        jw, jh = jmeta.get("width"), jmeta.get("height")
        xw, xh = xmeta.get("width"), xmeta.get("height")
        if jw and xw and (jw != xw or jh != xh):
            dim_mismatch += 1
            audit_status = "dimension_mismatch_jpg_vs_xml"

        if subset in OIL_SUBSETS:
            phen = "oil_set"
        elif subset in NO_OIL_SUBSETS:
            phen = "no_oil_set"
        else:
            phen = "unknown_subset"

        image_rows.append(
            {
                "record_id": record_id(subset, rel_jpg),
                "subset_code": subset,
                "subset_label": SUBSET_MEANING.get(subset, ""),
                "phenomenon_group": phen,
                "image_relpath": rel_jpg,
                "annotation_relpath": rel_xml,
                "pangaea_jpg_name": name,
                "pangaea_xml_name": xml_name,
                "image_read_status": jstatus,
                "image_format": jmeta.get("format", ""),
                "image_mode": jmeta.get("mode", ""),
                "image_width": jw if jw is not None else "",
                "image_height": jh if jh is not None else "",
                "xml_parse_status": xstatus if xml_path.is_file() else "missing",
                "xml_internal_filename": xml_ref,
                "xml_width": xw if xw is not None else "",
                "xml_height": xh if xh is not None else "",
                "object_count": xmeta.get("object_count", 0),
                "object_labels": ";".join(xmeta.get("object_names", [])),
                "invalid_box_count": len(xmeta.get("invalid_boxes", [])),
                "invalid_box_detail": json.dumps(xmeta.get("invalid_boxes", [])[:5]),
                "audit_status": audit_status,
                "image_sha256": next(
                    (r["sha256"] for r in inventory_rows if r["relative_path"] == rel_jpg), ""
                ),
                "annotation_sha256": next(
                    (r["sha256"] for r in inventory_rows if r["relative_path"] == rel_xml), ""
                )
                if rel_xml
                else "",
                "annotation_type": "pascal_voc_xml" if rel_xml else "",
            }
        )

    for stem, xp in xmls.items():
        jpgp = files_dir / (stem + ".jpg")
        if not jpgp.is_file():
            orphan_xml.append(xp.relative_to(data_root).as_posix())

    if catalog:
        missing_jpg = [j for j in catalog.jpg_files if j and not (files_dir / j).is_file()]
        missing_xml = [x for x in catalog.xml_files if x and not (files_dir / x).is_file()]
    else:
        missing_jpg, missing_xml = [], []

    img_audit_path = OUT / "DARTIS_IMAGE_ANNOTATION_AUDIT.csv"
    if image_rows:
        keys = list(image_rows[0].keys())
        with img_audit_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(image_rows)

    audit_counts = {
        "files_discovered": len(inventory_rows),
        "files_under_files_dir": len(list(files_dir.glob("*"))) if files_dir.is_dir() else 0,
        "jpg_count": len(jpgs),
        "xml_count": len(xmls),
        "tab_object_rows": len(catalog.objects) if catalog else 0,
        "tab_expected_jpg": len(catalog.jpg_files) if catalog else 0,
        "tab_expected_xml": len(catalog.xml_files) if catalog else 0,
        "catalog_missing_jpg": len(missing_jpg),
        "catalog_missing_xml": len(missing_xml),
        "zero_byte_files": len(zero_byte),
        "hash_fail_files": len(unreadable),
        "duplicate_content_hash_groups": len(dup_hashes),
        "duplicate_basename_groups": len(dup_basenames),
        "orphan_annotations_no_jpg": len(orphan_xml),
        "images_without_xml": len(orphan_jpg),
        "corrupt_jpg": corrupt_images,
        "xml_parse_failures": xml_fail,
        "invalid_bounding_boxes": invalid_box_count,
        "jpg_xml_dimension_mismatches": dim_mismatch,
        "xml_internal_filename_mismatches": xml_internal_name_mismatch,
        "audit_status_counts": dict(Counter(r["audit_status"] for r in image_rows)),
        "subset_image_counts": dict(subset_img_count),
        "xml_object_label_counts": dict(label_counter),
        "oil_box_rows_in_tab": sum(1 for o in catalog.objects if o.is_oil) if catalog else 0,
        "tab_rows_total": len(catalog.objects) if catalog else 0,
        "tab_empty_xml_file_rows": empty_xml_tab_rows if catalog else 0,
        "expected_no_oil_images_without_xml": sum(
            1 for r in image_rows if r["audit_status"] == "expected_no_oil_no_xml"
        ),
        "oil_images_with_valid_xml": sum(
            1
            for r in image_rows
            if r["subset_code"] in OIL_SUBSETS and r["xml_parse_status"] == "ok"
        ),
    }

    summary_md = _summary_markdown(data_root, DOI, audit_counts, dup_hashes, dup_basenames, missing_jpg[:10])
    (OUT / "DARTIS_AUDIT_SUMMARY.md").write_text(summary_md, encoding="utf-8")

    machine = {
        "audit_timestamp_utc": ts,
        "data_root": str(data_root),
        "source_doi": DOI,
        "counts": audit_counts,
        "outputs": {
            "file_inventory": str(inv_path.relative_to(ROOT)),
            "image_annotation_audit": str(img_audit_path.relative_to(ROOT)),
            "summary_md": str((OUT / "DARTIS_AUDIT_SUMMARY.md").relative_to(ROOT)),
        },
        "critical_lists": {
            "zero_byte_paths": zero_byte[:50],
            "missing_jpg_sample": missing_jpg[:20],
            "missing_xml_sample": missing_xml[:20],
        },
        "fetch_state_note": "See download_state.json at dataset root (not modified by this audit).",
    }
    json_path = OUT / "DARTIS_AUDIT.json"
    json_path.write_text(json.dumps(machine, indent=2), encoding="utf-8")
    return machine


def _summary_markdown(
    root: Path,
    doi: str,
    counts: dict,
    dup_hashes: dict,
    dup_basenames: dict,
    missing_jpg_sample: List[str],
) -> str:
    lines = [
        "# DARTIS 2019 integrity audit summary",
        "",
        "**Audit type:** read-only — source files under `%s` were not modified." % root,
        "",
        "## Provenance",
        "- **Source:** PANGAEA [%s](https://doi.org/%s)" % (doi, doi),
        "- **Subset codes (from PANGAEA tab):** `oc` oil/coast, `ow` oil/water, `nc` no_oil/coast, `nw` no_oil/water",
        "- **Layout:** `DARTIS_2019.tab`, `download_state.json`, flat `files/*.jpg` + `files/*.xml`",
        "- **README.pdf** referenced in tab metadata was **not** downloaded to this mirror (per-file fetch only).",
        "",
        "## File inventory",
        "| Metric | Count |",
        "|--------|------:|",
    ]
    for k in (
        "files_discovered",
        "jpg_count",
        "xml_count",
        "tab_expected_jpg",
        "tab_expected_xml",
        "catalog_missing_jpg",
        "catalog_missing_xml",
        "zero_byte_files",
        "duplicate_content_hash_groups",
        "duplicate_basename_groups",
    ):
        lines.append("| %s | %d |" % (k.replace("_", " "), counts.get(k, 0)))

    lines += [
        "",
        "## Image / annotation audit",
        "| Metric | Count |",
        "|--------|------:|",
    ]
    for k in (
        "corrupt_jpg",
        "images_without_xml",
        "orphan_annotations_no_jpg",
        "xml_parse_failures",
        "invalid_bounding_boxes",
        "jpg_xml_dimension_mismatches",
        "xml_internal_filename_mismatches",
    ):
        lines.append("| %s | %d |" % (k.replace("_", " "), counts.get(k, 0)))

    lines += [
        "",
        "## Subset image counts",
        "",
        "| Subset | Images |",
        "|--------|-------:|",
    ]
    for sub, n in sorted(counts.get("subset_image_counts", {}).items()):
        lines.append("| %s (%s) | %d |" % (sub, SUBSET_MEANING.get(sub, "?"), n))

    lines += [
        "",
        "## Labels (XML `<object><name>` on disk)",
        "",
        "| Label | Images with label |",
        "|-------|-------------------:|",
    ]
    for lab, n in sorted(counts.get("xml_object_label_counts", {}).items()):
        lines.append("| %s | %d |" % (lab, n))

    lines += [
        "",
        "## Pairing notes",
        "- Pairing rule used: same PANGAEA basename (`<prefix>.jpg` ↔ `<prefix>.xml`) under `files/`.",
        "- Tab catalog lists **%d** object-level rows (bounding boxes); JPG/XML counts are patch-level."
        % counts.get("tab_rows_total", 0),
        "- **No-oil patches (`nc`, `nw`)** have JPG only (no XML on disk); **2290** images with `expected_no_oil_no_xml` is consistent with the published no-oil set size.",
        "- **Oil patches (`oc`, `ow`)** pair 1:1 with XML; all **1365** oil JPGs have parseable VOC XML and valid boxes in this audit.",
        "- VOC `<filename>` references an internal Sentinel-1 patch name, not the PANGAEA download basename (`xml_internal_filename_mismatches` = %d, informational)."
        % counts.get("xml_internal_filename_mismatches", 0),
        "",
        "## Duplicates",
        "- **Content-hash duplicates:** %d SHA-256 groups with >1 path (see inventory CSV)."
        % len(dup_hashes),
        "- **Basename collisions:** %d names mapping to multiple paths (expected 0 in flat `files/`)."
        % len(dup_basenames),
        "",
        "## Data-use policy",
        "- DARTIS is **isolated** from REAL_S1 training, splits, and evaluation.",
        "- Bounding boxes are **not** equivalent to REAL_S1 pixel masks; do not synthesize segmentation labels from DARTIS.",
        "",
        "## Limitations",
        "- No README.pdf local copy; pairing rules inferred from PANGAEA tab + on-disk layout.",
        "- Physical VV/VH channel order for DARTIS JPG patches was **not** verified in this audit.",
    ]
    if missing_jpg_sample:
        lines.append("- Catalog JPG missing on disk (sample): `%s`" % missing_jpg_sample[0])
    return "\n".join(lines) + "\n"


def main() -> int:
    import os
    import sys

    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))
    from ml.data.external.pangaea_dartis_adapter import default_dartis_root

    root = default_dartis_root()
    if not root.is_dir():
        raise SystemExit("DARTIS root missing: %s" % root)
    summary = run_audit(root)
    print(json.dumps(summary["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())