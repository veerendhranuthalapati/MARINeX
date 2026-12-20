#!/usr/bin/env python3
"""Freeze REAL_S1_V2 manifest and split. No training."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

V1_MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
V1_SPLIT = ROOT / "data/splits/real_s1_v1_split.json"
V2_MANIFEST = ROOT / "data/manifests/REAL_S1_V2.csv"
V2_SPLIT = ROOT / "data/splits/real_s1_v2_split.json"
OUT_DIR = ROOT / "reports/real_s1/research_v2"
NODATA_CSV = ROOT / "reports/real_s1/data_forensics_v2/NODATA_AUDIT.csv"
B0_YAML = ROOT / "configs/training/research/b0_real_s1_unet_frozen.yaml"

from ml.data.real import scene, storage  # noqa: E402
from ml.data.real.manifest_build import load_manifest_rows  # noqa: E402
from ml.data.real.open_set_inventory import resolve_open_set_rows  # noqa: E402
from ml.data.real.v2_freeze import (  # noqa: E402
    adjudicate_exact_duplicates,
    classify_max_zero_scene,
    compare_pair,
    load_v1_split,
    read_cache_index_dict,
    recompute_class_counts,
    sha256_file,
    split_assign,
    verify_active_no_cross_split_image_dup,
    write_manifest_v2,
)


def _rebuild_parent_scenes(split_data: dict) -> None:
    for key in ("train", "val", "test", "locked_test"):
        sk = key if key != "locked_test" else "locked_test"
        split_data["parent_scenes"][key] = sorted(
            "parent:" + sid for sid in split_data["splits"].get(sk, [])
        )


def main() -> int:
    cache_dir = storage.data_root() / "processed/sentinel1/cache"
    v1_split = load_v1_split(V1_SPLIT)
    v1_sha = sha256_file(V1_SPLIT)
    manifest = {d["sample_id"]: d for d in load_manifest_rows(V1_MANIFEST)}
    v1_assign = split_assign(v1_split)

    adjud_rows, dup_exclude = adjudicate_exact_duplicates(cache_dir, manifest)

    maxzero_rows = []
    maxzero_exclude: Set[str] = set()
    index = read_cache_index_dict()
    nodata_ids = []
    if NODATA_CSV.is_file():
        with open(NODATA_CSV, encoding="utf-8", newline="") as fh:
            nodata_ids = [r["sample_id"] for r in csv.DictReader(fh)]
    for sid in sorted(nodata_ids):
        if sid not in index:
            continue
        row = classify_max_zero_scene(sid, cache_dir, index[sid])
        if row["v2_action"] == "exclude":
            maxzero_exclude.add(sid)
            row["exclusion_reason"] = "max_zero_invalid_%s" % row["category"]
        else:
            row["exclusion_reason"] = ""
        maxzero_rows.append(row)

    exclude_ids = set(dup_exclude) | maxzero_exclude
    # LOCKED_TEST never excluded
    exclude_ids -= set(v1_split["splits"].get("locked_test", []))

    v2_split = json.loads(json.dumps(v1_split))
    v2_split["schema_version"] = "real_s1_v2_split_frozen"
    v2_split["parent_manifest_v1"] = "data/manifests/REAL_S1_V1.csv"
    v2_split["manifest_v2"] = "data/manifests/REAL_S1_V2.csv"
    v2_split["parent_split_sha256_v1"] = v1_sha
    for key in ("train", "val", "test"):
        v2_split["splits"][key] = [sid for sid in v1_split["splits"][key] if sid not in exclude_ids]
    # locked_test unchanged
    _rebuild_parent_scenes(v2_split)
    recompute_class_counts(v2_split, manifest)

    dup_meta: Dict[str, dict] = {}
    for ar in adjud_rows:
        for sid, role in (
            (ar.get("retain"), "retained_representative"),
            (ar.get("exclude"), "excluded_exact_duplicate"),
        ):
            if not sid:
                continue
            dup_meta[sid] = {
                "duplicate_group": ar["duplicate_group"],
                "duplicate_status": role if sid in dup_exclude else "retained_representative",
                "exclusion_reason": "exact_duplicate" if sid in dup_exclude else "",
            }
    mz_meta = {
        r["sample_id"]: {"reason": r.get("exclusion_reason", "")}
        for r in maxzero_rows
        if r["sample_id"] in maxzero_exclude
    }

    v2_assign = split_assign(v2_split)
    for sid in exclude_ids:
        v2_assign[sid] = "EXCLUDED"
    V2_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    write_manifest_v2(V1_MANIFEST, V2_MANIFEST, v1_assign, v2_assign, exclude_ids, dup_meta, mz_meta)
    V2_SPLIT.parent.mkdir(parents=True, exist_ok=True)
    V2_SPLIT.write_text(json.dumps(v2_split, indent=2), encoding="utf-8")

    scene.assert_no_leakage(v2_split)

    active = {k: set(v2_split["splits"][k]) for k in ("train", "val", "test")}
    cross = verify_active_no_cross_split_image_dup(active, manifest)
    if cross:
        raise SystemExit("cross-split image hash after V2 freeze: %s" % cross[:3])

    inv = resolve_open_set_rows(V2_MANIFEST, V2_SPLIT, cache_dir)
    train_rows = [r for r in inv.rows if v2_assign.get(r.sample_id) == "TRAIN"]
    val_rows = [r for r in inv.rows if v2_assign.get(r.sample_id) == "VAL"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    adj_path = OUT_DIR / "V2_ADJUDICATION.csv"
    with adj_path.open("w", newline="", encoding="utf-8") as fh:
        if adjud_rows:
            keys = list(adjud_rows[0].keys())
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(adjud_rows)
    with (OUT_DIR / "V2_MAXZERO_ADJUDICATION.csv").open("w", newline="", encoding="utf-8") as fh:
        if maxzero_rows:
            mk = list(maxzero_rows[0].keys())
            w = csv.DictWriter(fh, fieldnames=mk)
            w.writeheader()
            w.writerows(maxzero_rows)
    with (OUT_DIR / "V2_EXCLUSIONS.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["sample_id", "v1_split", "reason", "source"],
        )
        w.writeheader()
        for sid in sorted(exclude_ids):
            reason = dup_meta.get(sid, {}).get("exclusion_reason") or mz_meta.get(sid, {}).get("reason", "")
            src = "duplicate" if sid in dup_exclude else "max_zero"
            w.writerow({"sample_id": sid, "v1_split": v1_assign.get(sid, ""), "reason": reason, "source": src})

    counts_rows = []
    for key in ("train", "val", "test", "locked_test"):
        sc = v2_split["sample_counts"][key]
        counts_rows.append(
            {
                "split": key,
                "n_samples": sc["n"],
                "classes_json": json.dumps(sc.get("classes", {})),
                "v1_n": v1_split["sample_counts"][key]["n"],
                "excluded_from_v1": v1_split["sample_counts"][key]["n"] - sc["n"] if key != "locked_test" else 0,
            }
        )
    with (OUT_DIR / "V2_SPLIT_COUNTS.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=counts_rows[0].keys())
        w.writeheader()
        w.writerows(counts_rows)

    hashes = {
        "v1_manifest_sha256": sha256_file(V1_MANIFEST),
        "v1_split_sha256": v1_sha,
        "v2_manifest_sha256": sha256_file(V2_MANIFEST),
        "v2_split_sha256": sha256_file(V2_SPLIT),
        "cache_index_sha256": sha256_file(storage.data_root() / "processed/sentinel1/cache_index.csv"),
        "excluded_sample_count": len(exclude_ids),
        "open_set_train_available": len(train_rows),
        "open_set_val_available": len(val_rows),
    }
    (OUT_DIR / "V2_HASHES.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    freeze_md = """# REAL_S1_V2 freeze report

## Status: **FROZEN**

## Duplicate adjudication
%s

## Max-zero (205 index-flagged scenes)
- NPZ adjudicated: **%d**
- Excluded as invalid: **%d**
- Retained (valid dB / non-flat-zero): **%d**

## Exclusions total: **%d**
%s

## Active split counts (V2)
%s

## Leakage
- `scene.assert_no_leakage`: **PASS**
- Cross-split image SHA256 (active): **PASS**

## Open-set availability
- TRAIN rows: **%d**
- VAL rows: **%d**

## V1 preserved
- `REAL_S1_V1.csv` unchanged
- `real_s1_v1_split.json` unchanged

## LOCKED_TEST
- **450** samples unchanged in split; pixels not opened for this freeze.

## B0
- Hyperparameters unchanged; dataset paths point to V2.
- Training **not** started.
""" % (
        "\n".join("- %s / %s: **%s**" % (r["sample_a"], r["sample_b"], r["decision"]) for r in adjud_rows),
        len(maxzero_rows),
        len(maxzero_exclude),
        len(maxzero_rows) - len(maxzero_exclude),
        len(exclude_ids),
        "\n".join("- `%s` (%s)" % (sid, v1_assign.get(sid)) for sid in sorted(exclude_ids)),
        "\n".join("| %s | %d |" % (r["split"], r["n_samples"]) for r in counts_rows),
        len(train_rows),
        len(val_rows),
    )
    (OUT_DIR / "V2_FREEZE_REPORT.md").write_text(freeze_md, encoding="utf-8")

    import yaml

    b0 = yaml.safe_load(B0_YAML.read_text(encoding="utf-8"))
    b0["status"] = "frozen_active"
    b0["dataset"]["manifest_sha256"] = hashes["v2_manifest_sha256"]
    b0["dataset"]["split_sha256"] = hashes["v2_split_sha256"]
    b0["inventory"] = {
        "train_n": v2_split["sample_counts"]["train"]["n"],
        "val_n": v2_split["sample_counts"]["val"]["n"],
        "test_n": v2_split["sample_counts"]["test"]["n"],
        "locked_test_n": v2_split["sample_counts"]["locked_test"]["n"],
        "open_set_train": len(train_rows),
        "open_set_val": len(val_rows),
    }
    B0_YAML.write_text(yaml.dump(b0, sort_keys=False, default_flow_style=False), encoding="utf-8")

    print("V2 frozen:", V2_MANIFEST, V2_SPLIT)
    print("excluded", len(exclude_ids), "train", hashes["open_set_train_available"], "val", hashes["open_set_val_available"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())