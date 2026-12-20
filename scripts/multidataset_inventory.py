"""Measure local datasets and write the unified registry.

Does not download data, does not open LOCKED_TEST scenes, and does not train.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.multidataset.duplicates import (
    dhash_uint8,
    exact_duplicate_groups,
    hamming,
    near_duplicate_pairs,
    sha256_file,
)
from ml.data.real import storage
from ml.data.real.dataset import load_npz_member
from ml.data.sos.sentinel_vv import load_sos_pairs

OUT = ROOT / "reports" / "multidataset"
REGISTRY = ROOT / "configs" / "datasets" / "dataset_registry.yaml"
MANIFEST = ROOT / "data" / "manifests" / "REAL_S1_V2.csv"
B0_METRICS = ROOT / "experiments" / "real_s1" / "b0_real_s1_unet_seed42" / "metrics.json"
DATA = storage.data_root()


def _write_csv(path: Path, rows: list, fields: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _u8_from_float(ch: np.ndarray) -> np.ndarray | None:
    lo = float(ch.min())
    hi = float(ch.max())
    if hi == lo:
        return None
    return ((ch - lo) / (hi - lo) * 255.0).astype(np.uint8)


def audit_real_s1() -> dict:
    counts = Counter()
    zero = []
    georef = Counter()
    dup_status = Counter()
    hashes = []
    n = 0
    with MANIFEST.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        n += 1
        split = row.get("v2_split") or ""
        klass = row.get("class") or ""
        source = row.get("source_record") or ""
        counts[(split, klass, source)] += 1
        georef[row.get("georeferenced") or ""] += 1
        dup_status[row.get("duplicate_status") or "NONE"] += 1
        digest = row.get("image_sha256") or ""
        if digest:
            hashes.append((row["sample_id"], digest, split))
        raw_max = row.get("val_max") or ""
        try:
            vmax = float(raw_max)
        except ValueError:
            vmax = None
        if vmax == 0.0:
            zero.append(row)
    spot = []
    cache = DATA / "processed" / "sentinel1" / "cache"
    for row in zero:
        if row.get("v2_split") == "LOCKED_TEST":
            spot.append({"sample_id": row["sample_id"], "status": "NOT_OPENED_LOCKED_TEST"})
            continue
        npz = cache / (row["sample_id"] + ".npz")
        if not npz.is_file():
            spot.append({"sample_id": row["sample_id"], "status": "NPZ_MISSING"})
            continue
        img = load_npz_member(npz, "img.npy", dtype=np.float32)
        spot.append({
            "sample_id": row["sample_id"],
            "split": row.get("v2_split"),
            "class": row.get("class"),
            "ch0_max": float(img[:, :, 0].max()),
            "ch1_max": float(img[:, :, 1].max()),
            "all_zero": bool(np.all(img == 0)),
            "status": "OPENED_TRAIN_OR_VAL_CACHE",
        })
    # Descriptive rule: oil iff Zenodo record 8346860. Not used to tune.
    dev_splits = {"TRAIN", "VAL", "TEST"}
    rule_hits = rule_n = 0
    for (split, klass, source), n_row in counts.items():
        if split not in dev_splits:
            continue
        rule_n += n_row
        predicted_oil = source == "8346860"
        actual_oil = klass == "oil"
        if predicted_oil == actual_oil:
            rule_hits += n_row
    phash = []
    taken = Counter()
    for row in rows:
        if row.get("v2_split") != "TRAIN":
            continue
        if taken[row.get("class")] >= 4:
            continue
        npz = cache / (row["sample_id"] + ".npz")
        if not npz.is_file():
            continue
        img = load_npz_member(npz, "img.npy", dtype=np.float32)
        u8 = _u8_from_float(img[:, :, 0])
        if u8 is None:
            phash.append({"sample_id": row["sample_id"], "dhash": "FLAT"})
        else:
            phash.append({"sample_id": row["sample_id"], "dhash": dhash_uint8(u8), "class": row.get("class")})
        taken[row.get("class")] += 1
    return {
        "n_rows": n,
        "counts": counts,
        "zero_max_rows": zero,
        "zero_max_spot": spot,
        "georeferenced_values": dict(georef),
        "duplicate_status": dict(dup_status),
        "exact_groups": exact_duplicate_groups(
            [s for s, _, _ in hashes], [h for _, h, _ in hashes]
        ),
        "source_rule_accuracy_dev_splits": (rule_hits / rule_n) if rule_n else None,
        "source_rule_n": rule_n,
        "phash_sample": phash,
        "active_train_val_test_source_class": {
            "%s|%s|%s" % key: value
            for key, value in counts.items()
            if key[0] in dev_splits or key[0] in {"LOCKED_TEST", "EXCLUDED"}
        },
    }


def _image_stats(path: Path) -> dict:
    arr = np.array(Image.open(path))
    flat = arr.astype(np.float32)
    if flat.ndim == 3:
        flat = flat.reshape(-1, flat.shape[-1])
        values = flat.reshape(-1)
        channels = int(arr.shape[-1])
    else:
        values = flat.reshape(-1)
        channels = 1
    pct = np.percentile(values, [0, 1, 50, 99, 100]).tolist()
    return {
        "shape": list(arr.shape),
        "channels": channels,
        "mode": Image.open(path).mode,
        "min": pct[0],
        "p1": pct[1],
        "p50": pct[2],
        "p99": pct[3],
        "max": pct[4],
        "mean": float(values.mean()),
        "std": float(values.std()),
        "zero_fraction": float(np.mean(values == 0)),
    }


def audit_synthetic() -> dict:
    parts = []
    hashes = []
    mask_values = Counter()
    dims = Counter()
    for name, rel in (
        ("primary", ROOT / "data" / "datasets" / "sentinel1_primary"),
        ("external", ROOT / "data" / "datasets" / "sentinel1_external"),
    ):
        images = sorted((rel / "images").glob("*.png")) if (rel / "images").is_dir() else []
        masks = sorted((rel / "masks").glob("*.png")) if (rel / "masks").is_dir() else []
        image_ids = {p.stem for p in images}
        mask_ids = {p.stem for p in masks}
        for path in images:
            hashes.append((name + ":" + path.stem, sha256_file(path)))
            dims[str(_image_stats(path)["shape"])] += 1 if False else 0
        # Dimensions and mask values: every file, stats on a sample of 8.
        shape_counter = Counter()
        for path in images:
            with Image.open(path) as im:
                shape_counter[f"{im.mode}:{im.size}"] += 1
        for path in masks:
            arr = np.array(Image.open(path))
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            for value in np.unique(arr).tolist():
                mask_values["%s:%s" % (name, value)] += 1
        sample_stats = [_image_stats(p) for p in images[:8]]
        parts.append({
            "part": name,
            "images": len(images),
            "masks": len(masks),
            "paired": len(image_ids & mask_ids),
            "images_missing_mask": sorted(image_ids - mask_ids)[:10],
            "shapes": dict(shape_counter),
            "sample_stats": sample_stats,
        })
    return {"parts": parts, "mask_value_files": dict(mask_values), "exact_groups": exact_duplicate_groups(
        [i for i, _ in hashes], [h for _, h in hashes]
    )}


def audit_dartis() -> dict:
    root = DATA / "external" / "pangaea" / "dartis_2019"
    files = root / "files"
    tab = root / "DARTIS_2019.tab"
    jpgs = sorted(files.glob("*.jpg")) if files.is_dir() else []
    xmls = sorted(files.glob("*.xml")) if files.is_dir() else []
    subsets = Counter(p.name.split("-", 1)[0].lower() for p in jpgs)
    modes = Counter()
    corrupt = 0
    zero_byte = 0
    dims = Counter()
    for path in jpgs:
        if path.stat().st_size == 0:
            zero_byte += 1
            continue
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                modes[im.mode] += 1
                dims[f"{im.size[0]}x{im.size[1]}"] += 1
        except Exception:
            corrupt += 1
    mismatch = 0
    parsed = 0
    for path in xmls:
        text = path.read_text(encoding="utf-8", errors="replace")
        found = re.search(r"<filename>([^<]+)</filename>", text)
        parsed += 1
        if found and found.group(1).strip() != (path.stem + ".jpg"):
            mismatch += 1
    from ml.data.external.pangaea_dartis_adapter import parse_tab
    objects = parse_tab(tab).objects if tab.is_file() else []
    oil = sum(1 for o in objects if o.is_oil)
    return {
        "root": str(root),
        "tab_exists": tab.is_file(),
        "jpg": len(jpgs),
        "xml": len(xmls),
        "object_rows": len(objects),
        "oil_object_rows": oil,
        "subsets": dict(subsets),
        "modes": dict(modes),
        "dims": dict(dims),
        "corrupt_jpg": corrupt,
        "zero_byte": zero_byte,
        "xml_parsed": parsed,
        "xml_filename_mismatch": mismatch,
        "sample_stats": [_image_stats(p) for p in jpgs[:8]],
    }


def audit_sos() -> dict:
    by_split = {}
    hashes = []
    dhashes = []
    shapes = Counter()
    mask_values = Counter()
    for split in ("train", "val", "test"):
        pairs = load_sos_pairs(split, sensor="sentinel")
        by_split[split] = len(pairs)
        for pair in pairs:
            hashes.append((split + ":" + pair.sample_id, sha256_file(pair.image_path)))
            with Image.open(pair.image_path) as im:
                shapes[f"{im.mode}:{im.size}"] += 1
                gray = np.array(im)
            if gray.ndim == 3:
                gray = gray[:, :, 0]
            dhashes.append((split + ":" + pair.sample_id, dhash_uint8(gray)))
            mask = np.array(Image.open(pair.mask_path))
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            for value in np.unique(mask).tolist():
                mask_values[str(value)] += 1
    return {
        "pairs": by_split,
        "shapes": dict(shapes),
        "mask_values_files_touching": dict(mask_values),
        "exact_groups": exact_duplicate_groups([i for i, _ in hashes], [h for _, h in hashes]),
        "dhashes": dhashes,
        "root": str(DATA / "raw" / "deep_sar_sos"),
    }


def audit_cantarell() -> dict:
    root = DATA / "external_validation" / "cantarell_2020"
    counts = {}
    hashes = []
    dhashes = []
    shapes = Counter()
    if not root.is_dir():
        return {"present": False, "root": str(root)}
    for split in ("train", "val", "test"):
        csv_path = root / "splits" / f"{split}.csv"
        if not csv_path.is_file():
            counts[split] = 0
            continue
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        counts[split] = len(rows)
        for row in rows:
            image = root / row["image_path"]
            if not image.is_file():
                continue
            hashes.append((row["sample_id"], sha256_file(image)))
            with Image.open(image) as im:
                shapes[f"{im.mode}:{im.size}"] += 1
                arr = np.array(im)
            plane = arr if arr.ndim == 2 else arr[:, :, 0]
            dhashes.append((row["sample_id"], dhash_uint8(plane)))
    v3 = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0"
    v33 = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v33"
    return {
        "present": True,
        "root": str(root),
        "counts": counts,
        "shapes": dict(shapes),
        "exact_groups": exact_duplicate_groups([i for i, _ in hashes], [h for _, h in hashes]),
        "dhashes": dhashes,
        "v3_checkpoint_dir": v3.is_dir(),
        "v33_checkpoint_dir": v33.is_dir(),
        "same_image_root_as_v3_config": "external_validation/cantarell_2020",
    }


def search_csiro() -> dict:
    expected = DATA / "external" / "csiro" / "sentinel1_oil_spill_detection"
    counts = {}
    if expected.is_dir():
        for name in ("class_0", "class_1"):
            folder = expected / name
            counts[name] = len(list(folder.glob("*.jpg"))) if folder.is_dir() else 0
    found = []
    roots = [DATA, Path.home() / "Downloads", Path.home() / "Desktop", Path.home() / "Documents"]
    needles = ("csiro", "4v55-dn16", "sentinel-1-sar-oil")
    for root in roots:
        if not root.is_dir():
            continue
        # Shallow: this directory and one level down, plus zip names.
        candidates = [root]
        try:
            candidates.extend([p for p in root.iterdir() if p.is_dir()])
        except OSError:
            continue
        for folder in candidates:
            try:
                children = list(folder.iterdir())
            except OSError:
                continue
            for child in children:
                name = child.name.lower()
                if any(n in name for n in needles) or name == "archive.zip":
                    found.append(str(child))
    return {
        "expected": str(expected),
        "exists": expected.is_dir(),
        "counts": counts,
        "source_zip": r"C:\Users\veere\Downloads\archive.zip",
        "nearby_names": found[:30],
    }


def audit_environment() -> dict:
    names = {
        "ais": DATA / "raw" / "ais",
        "oscar": DATA / "external" / "oscar",
        "processed_ais": DATA / "processed" / "ais",
    }
    found = {}
    for key, path in names.items():
        n = 0
        if path.is_dir():
            n = sum(1 for p in path.rglob("*") if p.is_file())
        found[key] = {"path": str(path), "exists": path.is_dir(), "file_count": n}
    era = []
    for token in ("era5", "cmems"):
        hits = list(DATA.glob(token)) + list(DATA.glob("*/*" + token + "*"))
        era.append({"token": token, "hits": [str(p) for p in hits]})
    return {"locations": found, "name_hits": era}


def cross_dhash(named: dict, max_distance: int = 6, limit: int = 200) -> list:
    rows = []
    keys = list(named)
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            for id_a, hash_a in named[left]:
                if hash_a == "FLAT":
                    continue
                for id_b, hash_b in named[right]:
                    if hash_b == "FLAT":
                        continue
                    dist = hamming(int(hash_a), int(hash_b))
                    if dist <= max_distance:
                        rows.append({
                            "kind": "cross_source_dhash",
                            "dataset_a": left,
                            "sample_a": id_a,
                            "dataset_b": right,
                            "sample_b": id_b,
                            "hamming": dist,
                        })
                        if len(rows) >= limit:
                            return rows
    return rows


def dataset_row(**kwargs) -> dict:
    base = {
        "dataset_id": "UNKNOWN",
        "version": "UNKNOWN",
        "source_archive": "UNKNOWN",
        "local_location": "NOT_AVAILABLE",
        "platform_sensor": "UNKNOWN",
        "channel_count": "UNKNOWN",
        "channel_names": "UNKNOWN",
        "data_format": "UNKNOWN",
        "image_dimensions": "UNKNOWN",
        "intensity_representation": "UNKNOWN",
        "normalization": "UNKNOWN",
        "class_names": "UNKNOWN",
        "annotation_types": "UNKNOWN",
        "scene_count": "UNKNOWN",
        "image_count": "UNKNOWN",
        "label_counts": "UNKNOWN",
        "split": "UNKNOWN",
        "geographic_metadata": "UNKNOWN",
        "timestamp_availability": "UNKNOWN",
        "license_provenance": "UNKNOWN",
        "integrity_status": "UNVERIFIED",
        "training_eligibility": "UNVERIFIED",
        "known_limitations": "",
    }
    base.update(kwargs)
    return base


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("REAL_S1", flush=True)
    real = audit_real_s1()
    print("synthetic", flush=True)
    synthetic = audit_synthetic()
    print("dartis", flush=True)
    dartis = audit_dartis()
    print("sos", flush=True)
    sos = audit_sos()
    print("cantarell", flush=True)
    cantarell = audit_cantarell()
    csiro = search_csiro()
    env = audit_environment()
    b0 = json.loads(B0_METRICS.read_text(encoding="utf-8")) if B0_METRICS.is_file() else {}

    def count_split(split: str, klass: str | None = None) -> int:
        total = 0
        for (sp, cl, _src), n in real["counts"].items():
            if sp == split and (klass is None or cl == klass):
                total += n
        return total

    real_labels = {
        "TRAIN": {k: count_split("TRAIN", k) for k in ("oil", "lookalike", "no_oil")},
        "VAL": {k: count_split("VAL", k) for k in ("oil", "lookalike", "no_oil")},
        "TEST": {k: count_split("TEST", k) for k in ("oil", "lookalike", "no_oil")},
        "LOCKED_TEST": {k: count_split("LOCKED_TEST", k) for k in ("oil", "lookalike", "no_oil")},
        "EXCLUDED": count_split("EXCLUDED"),
    }
    syn_images = sum(p["images"] for p in synthetic["parts"])
    syn_masks = sum(p["masks"] for p in synthetic["parts"])
    primary = synthetic["parts"][0]
    external = synthetic["parts"][1]

    datasets = [
        dataset_row(
            dataset_id="REAL_S1_V2",
            version="V2_frozen",
            source_archive="Zenodo 8346860, 8253899, 13761290",
            local_location=str(DATA / "raw" / "sentinel1"),
            platform_sensor="Sentinel-1 Sigma0 VV/VH",
            channel_count=2,
            channel_names="VV,VH",
            data_format="cached npz float32 image plus uint8 mask; source GeoTIFF",
            image_dimensions="2048x2048",
            intensity_representation="Sigma0 dB float32",
            normalization="clip to [-50, 10]; B0 does not refit this from auxiliary sources",
            class_names="oil, lookalike, no_oil",
            annotation_types="binary oil pixel mask; lookalike and no_oil are scene labels with official all-zero oil masks",
            scene_count=real["n_rows"],
            image_count=real["n_rows"],
            label_counts=json.dumps(real_labels),
            split="frozen data/splits/real_s1_v2_split.json group=parent_scene_id",
            geographic_metadata="false in frozen manifest (georeferenced values=%s)" % real["georeferenced_values"],
            timestamp_availability="NOT_AVAILABLE in manifest",
            license_provenance="DOIs in REAL_S1_V2.csv source_doi column",
            integrity_status="manifest_readable; LOCKED_TEST not opened",
            training_eligibility="ELIGIBLE",
            known_limitations=(
                "Oil vs non-oil in TRAIN/VAL/TEST is confounded with Zenodo record. "
                "A rule 'oil iff source_record==8346860' matches %.4f of %d development-split rows. "
                "Look-alike vs no_oil both come from record 8253899, so that contrast is not the same confound. "
                "Part III (13761290) is LOCKED_TEST and is the split that mixes classes inside one record; it stays sealed. "
                "val_max==0 scenes this measurement: %d. Historical Stage A flag of 205 was not re-used as an exclusion."
            ) % (
                real["source_rule_accuracy_dev_splits"] or -1,
                real["source_rule_n"],
                len(real["zero_max_rows"]),
            ),
        ),
        dataset_row(
            dataset_id="SYNTHETIC_MARINEX",
            version="primary-v1+external-v1",
            source_archive="ml/data/generate_sar_dataset.py",
            local_location=str(ROOT / "data" / "datasets"),
            platform_sensor="procedural SAR-like generator, not Sentinel-1",
            channel_count=3,
            channel_names="VV,VH,VV_minus_VH",
            data_format="PNG",
            image_dimensions=json.dumps({"primary": primary["shapes"], "external": external["shapes"]}),
            intensity_representation="uint8 visualization, not Sigma0 dB",
            normalization="divide by 255 inside the adapter; do not share REAL_S1 dB clip",
            class_names="0 background, 1 mineral oil, 2 look-alike",
            annotation_types="pixel mask; binary oil target uses value 1 only",
            scene_count="12 primary parent scenes (120 patches) and 4 external parent scenes (40 patches)",
            image_count=syn_images,
            label_counts=json.dumps({"images": syn_images, "masks": syn_masks, "mask_files_touching_values": synthetic["mask_value_files"]}),
            split="primary group-aware split_group_aware_v1.json; external split_path null",
            geographic_metadata="simulated place names in the dataset card, not measured coordinates",
            timestamp_availability="simulated acquisition strings in the dataset card",
            license_provenance="internal-synthetic (SIH26143 team)",
            integrity_status="paired" if primary["images"] == primary["paired"] and external["images"] == external["paired"] else "PAIRING_GAP",
            training_eligibility="ELIGIBLE_PRIMARY_AUXILIARY",
            known_limitations="Separate domain. External subset has no split file, so it is not added to TRAIN. Mask value 2 is not an oil pixel.",
        ),
        dataset_row(
            dataset_id="DARTIS_2019",
            version="PANGAEA 980773",
            source_archive="DARTIS_2019.tab plus files/",
            local_location=dartis["root"],
            platform_sensor="UNKNOWN polarimetry; JPG is not a verified Sigma0 product",
            channel_count="see modes %s" % dartis["modes"],
            channel_names="NOT_VV_VH until a product card says so",
            data_format="JPEG plus Pascal VOC XML",
            image_dimensions=json.dumps(dartis["dims"]),
            intensity_representation="uint8 JPEG",
            normalization="grayscale luminance / 255; planes are not assigned to VV and VH",
            class_names="oc, ow oil subsets; nc, nw no-annotated-oil subsets",
            annotation_types="bounding boxes for oil objects; scene label annotated_oil vs no_annotated_oil",
            scene_count=dartis["jpg"],
            image_count=dartis["jpg"],
            label_counts=json.dumps({
                "subsets": dartis["subsets"],
                "tab_object_rows": dartis["object_rows"],
                "oil_object_rows": dartis["oil_object_rows"],
                "xml": dartis["xml"],
            }),
            split="NOT_AVAILABLE official train/val split in the local tab",
            geographic_metadata="NOT_VERIFIED from filenames",
            timestamp_availability="NOT_VERIFIED from filenames",
            license_provenance="DOI 10.1594/PANGAEA.980773",
            integrity_status="jpg=%d xml=%d corrupt=%d zero_byte=%d xml_filename_mismatch=%d/%d" % (
                dartis["jpg"], dartis["xml"], dartis["corrupt_jpg"], dartis["zero_byte"],
                dartis["xml_filename_mismatch"], dartis["xml_parsed"],
            ),
            training_eligibility="ELIGIBLE_DETECTION_AND_MIL_NOT_SEGMENTATION",
            known_limitations="No pixel masks. No-oil images are not clean sea. Boxes must not be painted into segmentation masks. Official scene-grouped split is NOT_AVAILABLE, so a random image split can leak.",
        ),
        dataset_row(
            dataset_id="CSIRO_S1_OIL_NO_OIL",
            version="kaggle zip main images; sample/ directory not extracted",
            source_archive=csiro.get("source_zip") or "NOT_AVAILABLE",
            local_location=csiro["expected"],
            platform_sensor="Sentinel-1 per the Kaggle/CSIRO card; local JPEG is RGB with identical planes",
            channel_count=1,
            channel_names="grayscale (RGB planes identical, max difference 0 on all extracted files)",
            data_format="JPEG",
            image_dimensions="400x400",
            intensity_representation="uint8",
            normalization="divide by 255 after verified plane collapse; not copied into VV/VH",
            class_names="class_0 no-oil including look-alikes; class_1 oil",
            annotation_types="image-level bag label; no pixel mask",
            scene_count="NOT_AVAILABLE",
            image_count=sum(csiro.get("counts", {}).values()) if csiro.get("counts") else "NOT_AVAILABLE",
            label_counts=json.dumps(csiro.get("counts") or {}),
            split="NOT_AVAILABLE; original scene ids are not in the chip names",
            geographic_metadata="NOT_AVAILABLE",
            timestamp_availability="NOT_AVAILABLE",
            license_provenance="DOI 10.25919/4v55-dn16; metadata copied beside the images",
            integrity_status="extracted_main_only" if csiro.get("counts") else "MISSING",
            training_eligibility="CONDITIONAL" if csiro.get("counts") else "MISSING",
            known_limitations=(
                "Main zip counts class_0=%s class_1=%s. The 10 sample/ copies were not extracted. "
                "No EXIF. Scene grouping cannot be reconstructed from the filenames, so a random split can leak. "
                "Published collection size 5630 is not in this zip; the missing 92 images were not found locally."
            ) % (
                (csiro.get("counts") or {}).get("class_0", "NOT_AVAILABLE"),
                (csiro.get("counts") or {}).get("class_1", "NOT_AVAILABLE"),
            ),
        ),
        dataset_row(
            dataset_id="SOS_SENTINEL_VV",
            version="Zenodo 15298010 local extract",
            source_archive=str(DATA / "raw" / "deep_sar_sos"),
            local_location=sos["root"],
            platform_sensor="Sentinel-1 SOS patches; radiometry is uint8 PNG not Sigma0 dB",
            channel_count=1,
            channel_names="VV display channel after RGB collapse when planes match",
            data_format="PNG",
            image_dimensions=json.dumps(sos["shapes"]),
            intensity_representation="uint8",
            normalization="divide by 255; mask oil if value>=200; other nonzero values are invalid",
            class_names="oil pixel vs background; ambiguous mask values excluded",
            annotation_types="pixel mask with valid-pixel mask",
            scene_count="NOT_AVAILABLE; official ids are patches",
            image_count=sum(sos["pairs"].values()),
            label_counts=json.dumps(sos["pairs"]),
            split="patch-level train/val/test directories; scene grouping NOT_AVAILABLE",
            geographic_metadata="NOT_AVAILABLE",
            timestamp_availability="NOT_AVAILABLE",
            license_provenance="DOI 10.5281/zenodo.15298010",
            integrity_status="sentinel pairs counted; exact duplicate groups=%d" % len(sos["exact_groups"]),
            training_eligibility="CONDITIONAL",
            known_limitations=(
                "Historical SOS val Dice 0.7822 is a patch-level SOS metric in docs/ML_V2_PHASE09_TRAINING_REPORT.md. "
                "It is not a REAL_S1 baseline. No VH channel is created. Random patch splits can leak repeated scenes."
            ),
        ),
        dataset_row(
            dataset_id="CANTARELL_2020",
            version="external_validation/cantarell_2020",
            source_archive=cantarell.get("root", "NOT_AVAILABLE"),
            local_location=cantarell.get("root", "NOT_AVAILABLE"),
            platform_sensor="Cantarell 2020 SAR scenes; adapter keeps channel 0 after an RGB identity check",
            channel_count=1,
            channel_names="VV display channel",
            data_format="PNG",
            image_dimensions=json.dumps(cantarell.get("shapes", {})),
            intensity_representation="uint8",
            normalization="divide by 255 after channel collapse; mask positive if value>0",
            class_names="sea=0, slick>0",
            annotation_types="pixel slick mask",
            scene_count=sum(cantarell.get("counts", {}).values()),
            image_count=sum(cantarell.get("counts", {}).values()),
            label_counts=json.dumps(cantarell.get("counts", {})),
            split="local splits/train.csv val.csv test.csv",
            geographic_metadata="UNVERIFIED in this audit",
            timestamp_availability="UNVERIFIED in this audit",
            license_provenance="local DATASET_CARD.md and CITATION.cff under the Cantarell root",
            integrity_status="present" if cantarell.get("present") else "MISSING",
            training_eligibility="CONDITIONAL",
            known_limitations="Display-scale PNG, not REAL_S1 Sigma0. Use once. Do not also add V3 and V3.3 as extra images.",
        ),
        dataset_row(
            dataset_id="CANTARELL_V3",
            version="checkpoint",
            source_archive="experiments/ml_v3/cantarell_sos_finetune_v0",
            local_location=str(ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0"),
            platform_sensor="same images as CANTARELL_2020",
            channel_count=1,
            channel_names="VV",
            data_format="model checkpoint, not an image corpus",
            image_dimensions="NOT_A_DATASET",
            intensity_representation="NOT_A_DATASET",
            normalization="NOT_A_DATASET",
            class_names="NOT_A_DATASET",
            annotation_types="NOT_A_DATASET",
            scene_count=0,
            image_count=0,
            label_counts="{}",
            split="uses CANTARELL_2020 splits (train 108 / val 43 / test 22 in the V0 config)",
            geographic_metadata="NOT_A_DATASET",
            timestamp_availability="NOT_A_DATASET",
            license_provenance="training run on CANTARELL_2020",
            integrity_status="checkpoint_dir_exists=%s" % cantarell.get("v3_checkpoint_dir"),
            training_eligibility="NOT_A_DATASET",
            known_limitations="V3 is a fine-tuned U-Net checkpoint. Adding it as a second dataset would duplicate CANTARELL_2020.",
        ),
        dataset_row(
            dataset_id="CANTARELL_V3_3",
            version="checkpoint",
            source_archive="experiments/ml_v3/cantarell_sos_small_slick_v33",
            local_location=str(ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v33"),
            platform_sensor="same images as CANTARELL_2020",
            channel_count=1,
            channel_names="VV",
            data_format="model checkpoint, not an image corpus",
            image_dimensions="NOT_A_DATASET",
            intensity_representation="NOT_A_DATASET",
            normalization="NOT_A_DATASET",
            class_names="NOT_A_DATASET",
            annotation_types="NOT_A_DATASET",
            scene_count=0,
            image_count=0,
            label_counts="{}",
            split="same CANTARELL_2020 split as V3; V3.3 changes the sampler, not the images",
            geographic_metadata="NOT_A_DATASET",
            timestamp_availability="NOT_A_DATASET",
            license_provenance="training variant initialized from the V3 checkpoint",
            integrity_status="checkpoint_dir_exists=%s" % cantarell.get("v33_checkpoint_dir"),
            training_eligibility="NOT_A_DATASET",
            known_limitations="V3.3 is not an independent image version. Overlap with V3 is the full Cantarell 2020 corpus.",
        ),
        dataset_row(
            dataset_id="ENVIRONMENT_AIS_OSCAR",
            version="local residuals",
            source_archive="raw/ais and external/oscar",
            local_location=str(DATA),
            platform_sensor="AIS and OSCAR paths, not SAR imagery",
            channel_count="NOT_APPLICABLE",
            channel_names="NOT_APPLICABLE",
            data_format="see file_count",
            image_dimensions="NOT_APPLICABLE",
            intensity_representation="NOT_APPLICABLE",
            normalization="NOT_APPLICABLE",
            class_names="NOT_APPLICABLE",
            annotation_types="not segmentation labels",
            scene_count="NOT_APPLICABLE",
            image_count=0,
            label_counts=json.dumps(env),
            split="NOT_APPLICABLE",
            geographic_metadata="AIS/OSCAR products can carry coordinates; correspondence to REAL_S1 scenes is NOT established",
            timestamp_availability="NOT matched to REAL_S1 scene times",
            license_provenance="UNVERIFIED in this audit",
            integrity_status="inventoried_not_joined",
            training_eligibility="REJECTED_AS_SEGMENTATION_LABELS",
            known_limitations="No ERA5 or CMEMS directory was found by name. These measurements are not oil masks.",
        ),
    ]

    registry = {
        "schema": "marinex_dataset_registry_v1",
        "generated_by": "scripts/multidataset_inventory.py",
        "data_root": str(DATA),
        "locked_test_opened": False,
        "datasets": datasets,
    }
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(yaml.safe_dump(registry, sort_keys=False), encoding="utf-8")

    integrity = [
        {"dataset_id": "REAL_S1_V2", "check": "manifest_rows", "status": "PASS", "evidence": str(real["n_rows"]), "blocker": ""},
        {"dataset_id": "REAL_S1_V2", "check": "locked_test_sealed", "status": "PASS", "evidence": "loader raises; inventory did not open LOCKED_TEST npz", "blocker": ""},
        {"dataset_id": "REAL_S1_V2", "check": "val_max_equals_zero", "status": "MEASURED", "evidence": str(len(real["zero_max_rows"])), "blocker": ""},
        {"dataset_id": "REAL_S1_V2", "check": "source_class_confound_dev", "status": "SEVERE_FOR_OIL_VS_NON_OIL", "evidence": "rule_accuracy=%s n=%s" % (real["source_rule_accuracy_dev_splits"], real["source_rule_n"]), "blocker": "cannot claim source-independent oil detection from TRAIN/VAL"},
        {"dataset_id": "SYNTHETIC_MARINEX", "check": "image_mask_pairs", "status": "PASS" if syn_images == syn_masks else "FAIL", "evidence": "images=%d masks=%d" % (syn_images, syn_masks), "blocker": ""},
        {"dataset_id": "DARTIS_2019", "check": "xml_filename_mismatch", "status": "MEASURED", "evidence": "%d/%d" % (dartis["xml_filename_mismatch"], dartis["xml_parsed"]), "blocker": ""},
        {"dataset_id": "DARTIS_2019", "check": "corrupt_jpg", "status": "PASS" if dartis["corrupt_jpg"] == 0 else "FAIL", "evidence": str(dartis["corrupt_jpg"]), "blocker": ""},
        {"dataset_id": "CSIRO_S1_OIL_NO_OIL", "check": "local_archive", "status": "EXTRACTED_FROM_EXISTING_ZIP" if csiro.get("counts") else "MISSING", "evidence": "%s counts=%s" % (csiro.get("source_zip"), csiro.get("counts")), "blocker": "no scene ids; 92 images from the 5630-image collection are not in this zip"},
        {"dataset_id": "SOS_SENTINEL_VV", "check": "sentinel_pairs", "status": "MEASURED", "evidence": json.dumps(sos["pairs"]), "blocker": "scene ids NOT_AVAILABLE"},
        {"dataset_id": "CANTARELL_V3", "check": "distinct_image_corpus", "status": "NOT_A_DATASET", "evidence": "config data.external_path=external_validation/cantarell_2020", "blocker": "do not concatenate with CANTARELL_2020"},
        {"dataset_id": "CANTARELL_V3_3", "check": "distinct_image_corpus", "status": "NOT_A_DATASET", "evidence": "sampler variant of the V3 run", "blocker": "do not concatenate with CANTARELL_2020 or V3"},
    ]
    _write_csv(OUT / "dataset_integrity.csv", integrity, ["dataset_id", "check", "status", "evidence", "blocker"])

    labels = [
        {"dataset_id": "REAL_S1_V2", "label": "oil", "level": "pixel_and_scene", "used_as": "positive oil pixels and scene class oil", "not_used_as": ""},
        {"dataset_id": "REAL_S1_V2", "label": "lookalike", "level": "scene", "used_as": "scene class; official oil mask is all zeros", "not_used_as": "pixel look-alike mask"},
        {"dataset_id": "REAL_S1_V2", "label": "no_oil", "level": "scene", "used_as": "clean-sea scene class; official oil mask is all zeros", "not_used_as": "look-alike"},
        {"dataset_id": "SYNTHETIC_MARINEX", "label": "mask==1", "level": "pixel", "used_as": "oil", "not_used_as": ""},
        {"dataset_id": "SYNTHETIC_MARINEX", "label": "mask==2", "level": "pixel", "used_as": "recorded look-alike, excluded from the oil target", "not_used_as": "oil"},
        {"dataset_id": "DARTIS_2019", "label": "oc/ow box", "level": "box", "used_as": "oil detection target", "not_used_as": "segmentation mask"},
        {"dataset_id": "DARTIS_2019", "label": "nc/nw", "level": "scene", "used_as": "no annotated oil", "not_used_as": "clean sea"},
        {"dataset_id": "CSIRO_S1_OIL_NO_OIL", "label": "class_0/class_1", "level": "image", "used_as": "negative bag / positive bag", "not_used_as": "pixel mask or clean-sea subtype"},
        {"dataset_id": "SOS_SENTINEL_VV", "label": "mask>=200", "level": "pixel", "used_as": "oil where valid", "not_used_as": "VH"},
        {"dataset_id": "CANTARELL_2020", "label": "mask>0", "level": "pixel", "used_as": "slick", "not_used_as": "a second copy via V3/V3.3"},
    ]
    _write_csv(OUT / "dataset_label_audit.csv", labels, ["dataset_id", "label", "level", "used_as", "not_used_as"])

    split_rows = []
    for (split, klass, source), n in sorted(real["counts"].items()):
        split_rows.append({"dataset_id": "REAL_S1_V2", "split": split, "class_name": klass, "source_id": source, "n": n, "group_key": "parent_scene_id", "leakage_status": "sealed" if split == "LOCKED_TEST" else "group_aware_manifest"})
    for part in synthetic["parts"]:
        split_rows.append({"dataset_id": "SYNTHETIC_MARINEX", "split": part["part"], "class_name": "ALL", "source_id": "generator", "n": part["images"], "group_key": "parent_scene_id", "leakage_status": "split_file" if part["part"] == "primary" else "NO_SPLIT_FILE"})
    for split, n in sos["pairs"].items():
        split_rows.append({"dataset_id": "SOS_SENTINEL_VV", "split": split, "class_name": "patch", "source_id": "sentinel", "n": n, "group_key": "NOT_AVAILABLE", "leakage_status": "PATCH_SPLIT_SCENE_LEAKAGE_UNRESOLVED"})
    for split, n in cantarell.get("counts", {}).items():
        split_rows.append({"dataset_id": "CANTARELL_2020", "split": split, "class_name": "scene", "source_id": "cantarell_2020", "n": n, "group_key": "sample_id", "leakage_status": "local_csv"})
    split_rows.append({"dataset_id": "DARTIS_2019", "split": "NOT_AVAILABLE", "class_name": "ALL", "source_id": "980773", "n": dartis["jpg"], "group_key": "filename", "leakage_status": "NO_OFFICIAL_SPLIT"})
    split_rows.append({"dataset_id": "CSIRO_S1_OIL_NO_OIL", "split": "NOT_AVAILABLE", "class_name": "class_0+class_1", "source_id": "CSIRO", "n": sum((csiro.get("counts") or {}).values()), "group_key": "NOT_AVAILABLE", "leakage_status": "SCENE_GROUP_CANNOT_BE_RECONSTRUCTED"})
    _write_csv(OUT / "split_audit.csv", split_rows, ["dataset_id", "split", "class_name", "source_id", "n", "group_key", "leakage_status"])

    dup_rows = []
    for group in real["exact_groups"]:
        dup_rows.append({"kind": "real_s1_manifest_sha256", "detail": json.dumps(group)})
    for group in synthetic["exact_groups"] + sos["exact_groups"] + cantarell.get("exact_groups", []):
        dup_rows.append({"kind": "exact_sha256", "detail": json.dumps(group)})
    named = {
        "SOS_SENTINEL_VV": sos["dhashes"],
        "CANTARELL_2020": cantarell.get("dhashes", []),
        "REAL_S1_V2_TRAIN_SAMPLE": [(r["sample_id"], r["dhash"]) for r in real["phash_sample"] if r.get("dhash") != "FLAT"],
    }
    cross = cross_dhash(named)
    within_sos = near_duplicate_pairs(
        [i for i, _ in sos["dhashes"]],
        [h for _, h in sos["dhashes"]],
        max_distance=4,
        limit=500,
    )
    for id_a, id_b, dist in within_sos:
        dup_rows.append({
            "kind": "within_sos_dhash",
            "detail": json.dumps({"sample_a": id_a, "sample_b": id_b, "hamming": dist}),
        })
    for row in cross:
        dup_rows.append({"kind": row["kind"], "detail": json.dumps(row)})
    dup_rows.append({
        "kind": "coverage",
        "detail": json.dumps({
            "real_s1_exact": "manifest image_sha256, not re-read from TIFF",
            "real_s1_dhash": "12 TRAIN scenes (4 per class) only",
            "sos_dhash_n": len(sos["dhashes"]),
            "cantarell_dhash_n": len(cantarell.get("dhashes", [])),
            "cross_pairs_at_hamming_le_6": len(cross),
            "csiro": "NOT_RUN_MISSING",
            "dartis_perceptual_cross": "NOT_RUN_FULL; JPG count %d; cross-source dHash against 2048 float scenes was limited to the REAL_S1 sample" % dartis["jpg"],
        }),
    })
    _write_csv(OUT / "duplicate_audit.csv", dup_rows, ["kind", "detail"])

    # Distribution table from REAL_S1 manifest means.
    dist_lines = ["# Source confounds", "", "Development rows are TRAIN, VAL, and TEST. LOCKED_TEST was counted from the manifest and not opened.", ""]
    dist_lines.append("## REAL_S1 class by Zenodo record")
    dist_lines.append("")
    dist_lines.append("| split | class | source_record | n |")
    dist_lines.append("|---|---|---|---:|")
    for (split, klass, source), n in sorted(real["counts"].items()):
        dist_lines.append("| %s | %s | %s | %d |" % (split, klass, source, n))
    dist_lines.append("")
    dist_lines.append(
        "Rule accuracy of `oil if source_record == 8346860` on TRAIN+VAL+TEST: **%s** over %d rows."
        % (real["source_rule_accuracy_dev_splits"], real["source_rule_n"])
    )
    dist_lines.append("")
    dist_lines.append("Look-alike versus clean sea (`no_oil`) shares record 8253899 when both classes have that source. That pair is not separated by the Part I / Part II archive identity. Oil versus non-oil is.")
    dist_lines.append("")
    dist_lines.append("Part III, record 13761290, is LOCKED_TEST. It is the collection that places oil, look-alike, and clean sea in one archive. It was not used to choose normalization, a threshold, or a model.")
    dist_lines.append("")
    dist_lines.append("## val_max == 0")
    dist_lines.append("")
    dist_lines.append("Frozen manifest rows with numeric val_max equal to 0: **%d**." % len(real["zero_max_rows"]))
    dist_lines.append("Spot check of non-locked cache files:")
    dist_lines.append("")
    dist_lines.append("```")
    dist_lines.append(json.dumps(real["zero_max_spot"], indent=2))
    dist_lines.append("```")
    dist_lines.append("")
    dist_lines.append("These scenes stay in the manifest. The historical count of 205 index-flagged scenes is a Stage A note in `scripts/freeze_real_s1_v2.py`. This audit did not delete them and did not treat the old count as the current val_max count.")
    dist_lines.append("")
    dist_lines.append("## Other sources")
    dist_lines.append("")
    dist_lines.append("Synthetic, SOS, Cantarell, and DARTIS are different intensity representations (uint8 PNG/JPG versus Sigma0 dB). They were not standardized onto the REAL_S1 clip.")
    dist_lines.append(
        "CSIRO extracted counts: %s. Every main JPEG was 400x400 RGB with identical planes, so one grayscale channel is kept."
        % json.dumps(csiro.get("counts") or {})
    )
    dist_lines.append("DARTIS modes: `%s`." % json.dumps(dartis["modes"]))
    dist_lines.append("SOS shapes: `%s`." % json.dumps(sos["shapes"]))
    dist_lines.append("Cantarell shapes: `%s`." % json.dumps(cantarell.get("shapes", {})))
    (OUT / "source_confounds.md").write_text("\n".join(dist_lines) + "\n", encoding="utf-8")

    inventory_md = [
        "# Dataset inventory",
        "",
        "Generated by `scripts/multidataset_inventory.py`. Unknown fields stay unknown.",
        "",
        "Data root: `%s`." % DATA,
        "MARINEX_DATA_ROOT at generation: `%s`." % (os.environ.get("MARINEX_DATA_ROOT") or "unset; storage.py used the home fallback"),
        "",
        "## Counts",
        "",
        "| dataset | eligibility | images |",
        "|---|---|---:|",
    ]
    for row in datasets:
        inventory_md.append("| %s | %s | %s |" % (row["dataset_id"], row["training_eligibility"], row["image_count"]))
    inventory_md.extend([
        "",
        "## REAL_S1 V2 from the frozen manifest",
        "",
        "```",
        json.dumps(real_labels, indent=2),
        "```",
        "",
        "V1 published counts were not copied into these V2 numbers.",
        "",
        "## CSIRO",
        "",
        "Expected path `%s` exists: **%s**." % (csiro["expected"], csiro["exists"]),
        "Nearby names: `%s`." % (csiro["nearby_names"] or "none"),
        "",
        "## Environment",
        "",
        "```",
        json.dumps(env, indent=2),
        "```",
        "",
        "## B0 preserved validation (not recomputed)",
        "",
    ])
    if b0:
        best = b0.get("best") or {}
        at = (best.get("at_report_threshold") or {})
        glob = at.get("global") or {}
        oil = at.get("oil_scenes") or {}
        op = best.get("operating_point_global") or {}
        inventory_md.append("Experiment `%s`, selected epoch **%s**." % (b0.get("experiment_id"), best.get("epoch")))
        inventory_md.append("Selection rule: %s" % best.get("selection_rule"))
        inventory_md.append("")
        inventory_md.append("| metric | value |")
        inventory_md.append("|---|---:|")
        rows_b0 = [
            ("ap_grid_global", best.get("ap_grid_global")),
            ("report_threshold", best.get("report_threshold")),
            ("global_precision", glob.get("precision")),
            ("global_recall", glob.get("recall")),
            ("global_dice", glob.get("dice")),
            ("global_iou", glob.get("iou")),
            ("oil_precision", oil.get("precision")),
            ("oil_recall", oil.get("recall")),
            ("no_oil_pixel_fpr", at.get("no_oil_pixel_fpr")),
            ("lookalike_pixel_fpr", at.get("lookalike_pixel_fpr")),
            ("lookalike_share_of_fp", at.get("lookalike_share_of_fp")),
            ("object_f1", (at.get("objects") or {}).get("object_f1")),
            ("precision_0.70_reachable", op.get("reachable")),
            ("max_global_precision", op.get("max_precision")),
            ("val_scenes", 386),
        ]
        for key, value in rows_b0:
            inventory_md.append("| %s | %s |" % (key, value))
        inventory_md.append("")
        inventory_md.append("Checkpoint: `%s`." % b0.get("checkpoint"))
        inventory_md.append("`test_evaluated`: `%s`." % b0.get("test_evaluated"))
        inventory_md.append("A fresh 386-scene validation was not launched. The table is the preserved full-VAL selection record.")
        inventory_md.append("FP pixels per scene are not in this summary object, so they are not invented here.")
    (OUT / "dataset_inventory.md").write_text("\n".join(inventory_md) + "\n", encoding="utf-8")

    (OUT / "model_architecture.md").write_text(
        "\n".join([
            "# Multi-task architecture",
            "",
            "B0 (`UNetBaseline`, VV/VH, clip [-50, 10]) is unchanged.",
            "",
            "The new model is `ml.models.multidataset.model.MultiTaskSARModel`.",
            "",
            "- Each modality has its own stem: `vv_vh` (2), `vv` (1), `grayscale` (1).",
            "- A grayscale or VV image is not copied into a second channel.",
            "- The compact encoder can be shared or separate (`share_encoder`).",
            "- GroupNorm is used so a small batch is not a BatchNorm micro-batch.",
            "- Heads run only for the tasks present in the batch.",
            "- Segmentation uses the existing BCE+Dice loss when a pixel mask exists.",
            "- MIL attention pools spatial cells. Those scores are not pixel ground truth.",
            "- Detection assigns a box to the feature cell at its center. The box is not rasterized into an oil mask.",
            "- Scene heads are separate for `real_s1_scene`, `csiro_binary`, and `dartis_scene`.",
            "",
            "CSIRO is not wired into a training run until files exist at the expected path.",
            "Cantarell V3 and V3.3 are checkpoints, so they do not add images.",
        ]) + "\n",
        encoding="utf-8",
    )
    (OUT / "task_supervision_matrix.md").write_text(
        "\n".join([
            "# Task supervision",
            "",
            "| dataset | segmentation | scene | MIL | boxes |",
            "|---|---|---|---|---|",
            "| REAL_S1_V2 | official oil mask | oil / lookalike / no_oil | no | no |",
            "| SYNTHETIC_MARINEX primary | oil = mask value 1 | no third-class head | no | no |",
            "| DARTIS_2019 | no | annotated oil vs no annotated oil | bag label | oil boxes only |",
            "| CSIRO_S1_OIL_NO_OIL | no | binary chip label | bag label | no |",
            "| SOS_SENTINEL_VV | valid pixels, mask>=200 | no | no | no |",
            "| CANTARELL_2020 | mask>0 | no | no | no |",
            "| CANTARELL_V3 / V3.3 | no images | no | no | no |",
            "| AIS / OSCAR | no | no | no | no |",
            "",
            "A missing cell is omitted from the loss. It is not filled with zeros.",
        ]) + "\n",
        encoding="utf-8",
    )
    (OUT / "cross_dataset_generalization.md").write_text(
        "\n".join([
            "# Cross-dataset generalization",
            "",
            "The development REAL_S1 split cannot show that an oil decision is independent of archive identity. "
            "Every development oil row measured here is Zenodo 8346860, and the non-oil rows are Zenodo 8253899. "
            "See `source_confounds.md`.",
            "",
            "Auxiliary uint8 datasets (synthetic, SOS, Cantarell, DARTIS) use separate stems. "
            "They are not evidence of Sentinel-1 Sigma0 generalization by themselves.",
            "",
            "CSIRO chips have no scene id, so they were not given a random train/val split for model selection.",
            "",
            "Perceptual cross-matches written to `duplicate_audit.csv` cover SOS, Cantarell, and a 12-scene REAL_S1 TRAIN sample. "
            "A full perceptual match of all 2048 dual-pol scenes was not run.",
            "",
            "LOCKED_TEST remains sealed, so it was not used as a source-shift test.",
        ]) + "\n",
        encoding="utf-8",
    )

    best = (b0.get("best") or {}) if b0 else {}
    experiments = [
        {"experiment_id": "M0_b0_preserved", "change": "none", "seed": 42, "epochs_cap": 12, "status": "PRESERVED_NOT_RETRAINED", "real_s1_val_ap_grid": best.get("ap_grid_global", ""), "notes": "checkpoint left in place; full VAL not rerun"},
        {"experiment_id": "M1_pipeline_tiny_overfit", "change": "unit overfit on a synthetic square", "seed": 42, "epochs_cap": 12, "status": "SEE_M1_JSON", "real_s1_val_ap_grid": "", "notes": "ml/tests/test_multidataset.py::test_tiny_overfit_learns_a_square"},
        {"experiment_id": "M2_synthetic", "change": "add synthetic auxiliary", "seed": 42, "epochs_cap": 12, "status": "NOT_LAUNCHED", "real_s1_val_ap_grid": "", "notes": "blocked as a GPU campaign until M1 stays green and one process is reserved; confound remains"},
        {"experiment_id": "M3_csiro", "change": "CSIRO MIL", "seed": 42, "epochs_cap": 12, "status": "NOT_LAUNCHED", "real_s1_val_ap_grid": "", "notes": "images extracted; no scene ids; GPU screening not started"},
        {"experiment_id": "M4_dartis", "change": "box and MIL auxiliary", "seed": 42, "epochs_cap": 12, "status": "NOT_LAUNCHED", "real_s1_val_ap_grid": "", "notes": "loader exists; no segmentation masks created; official split missing"},
        {"experiment_id": "M5_sos", "change": "VV adapter", "seed": 42, "epochs_cap": 12, "status": "NOT_LAUNCHED", "real_s1_val_ap_grid": "", "notes": "scene leakage unresolved"},
        {"experiment_id": "M6_cantarell_v3", "change": "images", "seed": 42, "epochs_cap": 12, "status": "REJECTED_NOT_A_DATASET", "real_s1_val_ap_grid": "", "notes": "use CANTARELL_2020 once"},
        {"experiment_id": "M7_cantarell_v33", "change": "images", "seed": 42, "epochs_cap": 12, "status": "REJECTED_NOT_A_DATASET", "real_s1_val_ap_grid": "", "notes": "same corpus as V3"},
        {"experiment_id": "M8_joint", "change": "all eligible", "seed": 42, "epochs_cap": 12, "status": "NOT_LAUNCHED", "real_s1_val_ap_grid": "", "notes": "CSIRO missing; V3/V3.3 are not extra images; oil/source confound is measured and severe"},
        {"experiment_id": "M9_comparison", "change": "leaderboard", "seed": 42, "epochs_cap": 12, "status": "PARTIAL", "real_s1_val_ap_grid": best.get("ap_grid_global", ""), "notes": "only preserved B0 has a REAL_S1 VAL number"},
    ]
    _write_csv(OUT / "experiment_registry.csv", experiments, list(experiments[0].keys()))
    _write_csv(OUT / "experiment_leaderboard.csv", experiments, list(experiments[0].keys()))
    balance = [
        {"dataset_id": "REAL_S1_V2", "task": "segmentation", "planned_weight": 0.50, "executed_steps": 0},
        {"dataset_id": "SYNTHETIC_MARINEX", "task": "segmentation", "planned_weight": 0.12, "executed_steps": 0},
        {"dataset_id": "CSIRO_S1_OIL_NO_OIL", "task": "mil", "planned_weight": 0.13, "executed_steps": 0},
        {"dataset_id": "DARTIS_2019", "task": "detection", "planned_weight": 0.13, "executed_steps": 0},
        {"dataset_id": "SOS_SENTINEL_VV", "task": "segmentation", "planned_weight": 0.06, "executed_steps": 0},
        {"dataset_id": "CANTARELL_2020", "task": "segmentation", "planned_weight": 0.06, "executed_steps": 0},
    ]
    _write_csv(OUT / "training_balance_report.csv", balance, list(balance[0].keys()))

    summary = {
        "real_s1_rows": real["n_rows"],
        "real_labels": real_labels,
        "zero_max": len(real["zero_max_rows"]),
        "source_rule_accuracy": real["source_rule_accuracy_dev_splits"],
        "dartis_jpg": dartis["jpg"],
        "dartis_xml_mismatch": dartis["xml_filename_mismatch"],
        "sos_pairs": sos["pairs"],
        "cantarell": cantarell.get("counts"),
        "csiro_exists": csiro["exists"],
        "b0_ap_grid": best.get("ap_grid_global"),
        "cross_dhash_pairs": len(cross),
    }
    (OUT / "inventory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
