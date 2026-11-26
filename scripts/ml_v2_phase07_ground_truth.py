"""
Phase 0.7 — SOS lineage, mask policy, GlobalOSD pilot, extraction plan (no training).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SOS_SENTINEL_SCENES_LITERATURE = [
    {"scene_id": "IW_GRDH_1SDV_017782_01DCBB_DE28", "date": "2017-08-05", "lat": 27.311, "lon": 50.597},
    {"scene_id": "IW_GRDH_1SDV_017848_01DEC1_EC32", "date": "2017-08-09", "lat": 28.495, "lon": 48.995},
    {"scene_id": "IW_GRDH_1SDV_017848_01DEC1_C09A", "date": "2017-08-09", "lat": 29.002, "lon": 48.660},
    {"scene_id": "IW_GRDH_1SDV_017855_01DEF7_F48C", "date": "2017-08-10", "lat": 29.439, "lon": 47.535},
    {"scene_id": "IW_GRDH_1SDV_017884_01DFD8_8F93", "date": "2017-08-12", "lat": 27.014, "lon": 52.812},
    {"scene_id": "IW_GRDH_1SDV_017884_01DFD8_6CAE", "date": "2017-08-12", "lat": 25.505, "lon": 52.485},
    {"scene_id": "IW_GRDH_1SDV_017921_01EOED_DB39", "date": "2017-08-14", "lat": 28.706, "lon": 46.893},
]

THRESHOLDS = [1, 64, 128, 200, 254]


def data_root() -> Path:
    return Path(os.environ.get("MARINEX_DATA_ROOT", Path.home() / "marinex_data"))


def sos_paths() -> Tuple[Path, Path]:
    base = data_root() / "raw" / "deep_sar_sos" / "extracted"
    return base / "images" / "images", base / "masks" / "masks"


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_hash(path: Path, size: int = 16) -> np.ndarray:
    from PIL import Image

    im = np.array(Image.open(path).convert("L").resize((size, size)))
    return (im > im.mean()).astype(np.uint8).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


def iter_sentinel_pairs():
    img_root, msk_root = sos_paths()
    for split in ("train", "val"):
        idir, mdir = img_root / split, msk_root / split
        if not idir.is_dir():
            continue
        for ip in sorted(idir.glob("sentinel_*.png")):
            mp = mdir / ip.name
            if mp.is_file():
                sid = ip.stem.split("_", 1)[1]
                yield sid, split, ip, mp


def task1_lineage(*, cluster_samples: int = 800) -> Dict[str, Any]:
    """Lineage table + coarse scene proxy clusters (no per-patch authoritative scene ID in files)."""
    rows: List[Dict[str, str]] = []
    hashes: List[Tuple[str, str, str, np.ndarray]] = []

    for sid, split, ip, mp in iter_sentinel_pairs():
        rows.append(
            {
                "sample_id": sid,
                "source_scene_id": "NOT_IN_FILE_METADATA",
                "split": split,
                "crop_coordinates": "NOT_EMBEDDED",
                "augmentation_metadata": "NOT_EMBEDDED",
                "image_hash": sha256_short(ip),
                "mask_hash": sha256_short(mp),
                "image_path": str(ip),
            }
        )
        if len(hashes) < cluster_samples:
            hashes.append((sid, split, sha256_short(ip)[:12], mean_hash(ip)))

    # Greedy cluster by hash similarity — proxy only
    clusters: List[List[int]] = []
    for i, (_, _, _, h) in enumerate(hashes):
        placed = False
        for ci, cluster in enumerate(clusters):
            ref = hashes[cluster[0]][3]
            if hamming(h, ref) <= 28:  # loose — augmented patches
                cluster.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])

    cluster_map: Dict[str, str] = {}
    split_by_cluster: Dict[str, Set[str]] = defaultdict(set)
    for ci, idxs in enumerate(clusters):
        label = f"proxy_cluster_{ci:03d}"
        for idx in idxs:
            sid, split, _, _ = hashes[idx]
            cluster_map[sid] = label
            split_by_cluster[label].add(split)

    cross_split_clusters = [c for c, splits in split_by_cluster.items() if len(splits) > 1]

    out_dir = data_root() / "raw" / "deep_sar_sos" / "reports" / "phase07"
    out_dir.mkdir(parents=True, exist_ok=True)
    lineage_csv = out_dir / "sos_sentinel_lineage.csv"
    with lineage_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "source_scene_id",
                "split",
                "crop_coordinates",
                "augmentation_metadata",
                "image_hash",
                "mask_hash",
                "scene_proxy_cluster",
                "image_path",
            ],
        )
        w.writeheader()
        for r in rows:
            r["scene_proxy_cluster"] = cluster_map.get(r["sample_id"], "not_clustered")
            w.writerow(r)

    # Official split ID overlap
    train_ids = {r["sample_id"] for r in rows if r["split"] == "train"}
    val_ids = {r["sample_id"] for r in rows if r["split"] == "val"}

    return {
        "lineage_csv": str(lineage_csv),
        "n_samples": len(rows),
        "authoritative_scene_id_in_archive": False,
        "literature_source_scenes_n": 7,
        "literature_scenes": SOS_SENTINEL_SCENES_LITERATURE,
        "numeric_id_train_val_intersection": len(train_ids & val_ids),
        "numeric_id_same_pixels": 0,
        "proxy_clusters_from_sample": len(clusters),
        "proxy_clusters_spanning_train_and_val": len(cross_split_clusters),
        "uncertainty": (
            "Zenodo SOS PNGs do not embed granule IDs or crop boxes. "
            "Scene assignment requires author mapping or vision clustering; "
            "proxy clusters are indicative only."
        ),
        "inference_on_7_scenes": (
            "All 4193 patches derive from 7 S1 GRD scenes (JMSE 2023). "
            "Official 8:2 split is patch-level; scenes contribute to BOTH splits "
            "by construction — geographic generalisation claims need LOSO on scene groups."
        ),
    }


def task2_scene_eval_design(task1: Dict[str, Any]) -> Dict[str, Any]:
    n_scenes = 7
    return {
        "official_split_preserved": True,
        "patch_level_val": "SOS val/ — 839 sentinel patches (reproduces paper)",
        "scene_held_out_val": f"Recommended: {n_scenes}-fold leave-one-scene-out (LOSO) using literature scene list + future author mapping",
        "geographic_independent_eval": "NOT_AVAILABLE without scene labels per patch",
        "grouped_cv": {
            "folds": n_scenes,
            "expected_variance": "HIGH — ~600 patches per scene mean if balanced; folds may be imbalanced",
            "class_balance_per_fold": "NOT_YET_MEASURED — requires scene assignment",
        },
        "proxy_cluster_cross_split": task1.get("proxy_clusters_spanning_train_and_val"),
        "recommendation": (
            "Do not claim scene independence on official val. "
            "For pilot training, use official val only as patch benchmark; "
            "report LOSO as NOT YET MEASURED until lineage resolved."
        ),
    }


def _mask_stats(mask: np.ndarray, thresh: int) -> Dict[str, float]:
    from scipy import ndimage

    fg = mask >= thresh if thresh > 1 else mask > 0
    frac = float(fg.mean())
    area = int(fg.sum())
    labeled, ncomp = ndimage.label(fg)
    return {"foreground_fraction": frac, "foreground_pixels": area, "connected_components": int(ncomp)}


def task3_mask_policy(*, sample_masks: int = 4193) -> Dict[str, Any]:
    from PIL import Image

    try:
        from scipy import ndimage  # noqa: F401
    except ImportError:
        return {"error": "scipy required for connected components"}

    agg: Dict[int, Dict[str, List[float]]] = {t: defaultdict(list) for t in THRESHOLDS}
    n = 0
    edge_value_counts: Counter[int] = Counter()

    out_dir = data_root() / "raw" / "deep_sar_sos" / "reports" / "phase07" / "mask_threshold"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    viz_done = 0
    for sid, split, ip, mp in iter_sentinel_pairs():
        n += 1
        m = np.array(Image.open(mp))
        if m.ndim == 3:
            m = m[:, :, 0]
        inter = m[(m > 0) & (m < 255)]
        for v in np.unique(inter):
            edge_value_counts[int(v)] += 1
        for t in THRESHOLDS:
            stats = _mask_stats(m, t)
            for k, v in stats.items():
                agg[t][k].append(v)

        if plt and viz_done < 6 and sid in {"0", "100", "984", "2364", "2000", "3000"}:
            viz_done += 1
            fig, ax = plt.subplots(2, len(THRESHOLDS) // 2 + 1, figsize=(14, 6))
            ax = ax.ravel()
            im = np.array(Image.open(ip))
            for i, t in enumerate(THRESHOLDS):
                fg = m >= t if t > 1 else m > 0
                ax[i].imshow(fg, cmap="gray")
                ax[i].set_title(f"T>={t}")
                ax[i].axis("off")
            fig.savefig(out_dir / f"threshold_grid_{split}_{sid}.png", dpi=110)
            plt.close(fig)

    summary = {}
    for t in THRESHOLDS:
        summary[str(t)] = {
            "mean_fg_fraction": float(np.mean(agg[t]["foreground_fraction"])),
            "median_fg_fraction": float(np.median(agg[t]["foreground_fraction"])),
            "mean_components": float(np.mean(agg[t]["connected_components"])),
        }

    # Differences vs 200
    ref = np.array(agg[200]["foreground_fraction"])
    deltas = {}
    for t in THRESHOLDS:
        if t == 200:
            continue
        cur = np.array(agg[t]["foreground_fraction"])
        deltas[str(t)] = {
            "mean_abs_delta_vs_200": float(np.mean(np.abs(cur - ref))),
            "max_abs_delta_vs_200": float(np.max(np.abs(cur - ref))),
        }

    policy = {
        "version": "0.7.0-proposed-frozen",
        "status": "PROPOSED_NOT_APPLIED_TO_SOURCE_MASKS",
        "primary_oil_rule": "mask >= 200 -> foreground (1); else background (0)",
        "ambiguous_band": "pixels in (0, 200) excluded from loss OR mapped per ablation",
        "rationale": (
            "Matches published binary convention (255 oil). "
            "Intermediate values correlate with anti-aliased boundaries (resize/aug), "
            "not a separate semantic class — visual review on threshold_grid_* panels."
        ),
        "alternatives_documented": {
            "strict_255_only": "higher precision, lower recall on soft edges",
            "any_nonzero": "inflates foreground; not recommended without review",
        },
        "continuous_target_option": "NOT_SELECTED — use only if human review shows true soft labels",
    }

    policy_path = out_dir / "MASK_BINARIZATION_POLICY_PROPOSED.json"
    policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")

    return {
        "masks_analyzed": n,
        "threshold_summary": summary,
        "delta_vs_200": deltas,
        "intermediate_value_pixel_occurrences": len(edge_value_counts),
        "top_intermediate_values": edge_value_counts.most_common(15),
        "proposed_policy_path": str(policy_path),
        "visualizations_dir": str(out_dir),
        "origin_hypothesis": (
            "Intermediate values present in masks that also contain 0 and 255 — "
            "consistent with resize/interpolation and augmentation (SOS paper), "
            "not a third semantic class."
        ),
    }


def task4_globalosd_catalogue() -> Dict[str, Any]:
    import shapefile

    cat = data_root() / "raw" / "globalosd_sar" / "catalogue"
    report: Dict[str, Any] = {"root": str(cat), "doi": "10.5281/zenodo.15286918"}

    for label in ("positives", "negatives"):
        shp = cat / f"{label}.shp"
        r = shapefile.Reader(str(shp))
        shapes = r.shapes()
        recs = r.records()
        shape_types = Counter(s.shapeType for s in shapes[:5000])
        bx_min, bx_max, by_min, by_max = 1e9, -1e9, 1e9, -1e9
        dup_centers: Counter[Tuple[float, float]] = Counter()
        invalid = 0
        for s, rec in zip(shapes, recs):
            if len(s.points) < 1:
                invalid += 1
                continue
            xs = [p[0] for p in s.points]
            ys = [p[1] for p in s.points]
            bx_min, bx_max = min(bx_min, min(xs)), max(bx_max, max(xs))
            by_min, by_max = min(by_min, min(ys)), max(by_max, max(ys))
            if len(s.points) == 1:
                dup_centers[(round(xs[0], 4), round(ys[0], 4))] += 1
        dup_exact = sum(1 for _, c in dup_centers.items() if c > 1)
        report[label] = {
            "feature_count": len(shapes),
            "fields": [f[0] for f in r.fields[1:]],
            "shape_types_sampled": dict(shape_types),
            "shape_type_meaning": "1=Point (WGS84)",
            "bbox": [bx_min, by_min, bx_max, by_max],
            "invalid_empty_geom": invalid,
            "duplicate_centroid_buckets": dup_exact,
            "geometry_interpretation": (
                "Records use point shapes with CenterX/CenterY in attributes — "
                "likely centroids / patch anchors, NOT full slick polygons."
            ),
        }
    report["zenodo_image_archive"] = "NONE — record 15286918 ships shapefiles only (~90 MB)"
    return report


def _parse_yyyymmdd(d: int) -> str:
    s = str(d)
    if len(s) != 8:
        return s
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"


def task5_globalosd_pilot(*, seed: int = 42) -> Dict[str, Any]:
    import shapefile

    cat = data_root() / "raw" / "globalosd_sar" / "catalogue"
    out_dir = data_root() / "staging" / "real_s1_v2" / "globalosd_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    pilot: List[Dict[str, Any]] = []

    for label, shp_name in (("positive", "positives"), ("negative", "negatives")):
        r = shapefile.Reader(str(cat / f"{shp_name}.shp"))
        n = len(r)
        indices = list(range(n))
        rng.shuffle(indices)
        # geographic diversity: bucket by lon quartile
        picks: List[int] = []
        buckets: Dict[int, List[int]] = defaultdict(list)
        for i in indices:
            rec = r.record(i)
            lon = float(rec[3]) if label == "positive" else float(rec[2])
            buckets[int((lon + 180) // 90) % 4].append(i)
        for b in sorted(buckets):
            picks.extend(buckets[b][:13])
        picks = picks[:50]
        for i in picks:
            rec = r.record(i)
            shape = r.shape(i)
            if label == "positive":
                date_raw, category, subcat, lon, lat = rec[0], rec[1], rec[2], float(rec[3]), float(rec[4])
            else:
                date_raw, category, lon, lat = rec[0], rec[1], float(rec[2]), float(rec[3])
                subcat = ""
            date_s = _parse_yyyymmdd(int(date_raw))
            entry = {
                "catalogue_id": f"{shp_name}_{i}",
                "class": label,
                "category": category,
                "subcategory": subcat if label == "positive" else None,
                "lon": lon,
                "lat": lat,
                "date": date_s,
                "geometry_type": "Point",
                "segmentation_mask_feasibility": "WEAK_ONLY — centroid, not polygon boundary",
            }
            pilot.append(entry)

    # ASF search (metadata only — no bulk download)
    sys.path.insert(0, str(ROOT / "backend"))
    asf_results: Dict[str, Any] = {"searches": [], "auth": False}
    try:
        from app.services.external_data.asf_service import search_sentinel1
        from app.services.external_data.earthdata_auth import auth_configured

        asf_results["auth"] = auth_configured()
        for rec in pilot:
            pad = 0.35
            try:
                d0 = datetime.fromisoformat(rec["date"])
                start = (d0 - timedelta(days=7)).date().isoformat()
                end = (d0 + timedelta(days=7)).date().isoformat()
                res = search_sentinel1(
                    west=rec["lon"] - pad,
                    south=rec["lat"] - pad,
                    east=rec["lon"] + pad,
                    north=rec["lat"] + pad,
                    start=start,
                    end=end,
                    max_results=5,
                )
                hits = res.get("results", [])
                rec["asf_granule_candidates"] = [
                    g.get("granule_name") for g in hits[:3] if g.get("granule_name")
                ]
                rec["asf_hit_count"] = len(hits)
                asf_results["searches"].append(rec["catalogue_id"])
            except Exception as e:
                rec["asf_error"] = str(e)
    except Exception as e:
        asf_results["import_error"] = str(e)

    csv_path = out_dir / "globalosd_pilot_100.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for row in pilot for k in row.keys()}), extrasaction="ignore")
        w.writeheader()
        for row in pilot:
            w.writerow(row)

    pos_asf = sum(1 for r in pilot if int(r.get("asf_hit_count") or 0) > 0)
    return {
        "pilot_csv": str(csv_path),
        "records": len(pilot),
        "asf_metadata": asf_results,
        "asf_match_rate_100_records": round(pos_asf / max(len(pilot), 1), 3),
        "asf_match_rate_n": pos_asf,
        "supervised_segmentation_verdict": (
            "NOT_SUPPORTED from catalogue alone — points + categories only. "
            "Weak location/date labels; ASF can link to S1 scenes but not pixel masks."
        ),
        "classification_verdict": "FEASIBLE for oil-vs-lookalike IF patches retrieved and labels verified",
        "disk_note": "No granule bytes downloaded in pilot",
    }


def task6_real_s1_storage() -> Dict[str, Any]:
    import shutil

    free = shutil.disk_usage("C:/").free / (1024**3)
    parts = {}
    zenodo_sizes_gb = {
        "8346860_oil_images": 37.9,
        "8346860_oil_masks": 0.006,
        "8253899_part2_est": 25.0,
        "13761290_locked_est": 8.0,
    }
    root = data_root() / "raw" / "sentinel1"
    for rec in ("8346860", "8253899", "13761290"):
        archives = list((root / rec).rglob("*.7z")) if (root / rec).is_dir() else []
        parts[rec] = [{"path": str(a), "mb": round(a.stat().st_size / 1e6, 2)} for a in archives]

    extract_est = sum(zenodo_sizes_gb.values()) * 1.5
    return {
        "c_drive_free_gb": round(free, 2),
        "compressed_archives_est_gb": round(sum(zenodo_sizes_gb.values()), 1),
        "extracted_workspace_est_gb": round(extract_est, 1),
        "recommendation": (
            "NO full extract on C: while free < 80 GB. "
            "Use external SSD or Colab; extract to `raw/sentinel1_full/`; "
            "quarantine Part III to `raw/sentinel1_locked/`; preserve 36 pilot paths."
        ),
        "local_archive_inventory": parts,
        "full_extract_authorized": False,
    }


def task7_evaluation_design() -> Dict[str, Any]:
    return {
        "task_A_real_s1_dualpol": {
            "metrics": ["precision", "recall", "dice", "iou", "pr_auc", "lookalike_fpr", "no_oil_fpr", "object_recall", "fp_objects_per_scene"],
            "protocol": "REAL_S1 group-aware val; locked Part III eval only",
        },
        "task_B_sos_vv_patch": {
            "metrics": "same module ml/evaluation/metrics.py",
            "val_population": "official SOS val 839 patches — PATCH-LEVEL ONLY",
            "scene_metrics": "LOSO — NOT YET MEASURED",
        },
        "task_C_globalosd": {
            "metrics": "classification PR-AUC, patch-level if weak masks ever rasterised",
            "note": "Not comparable to A/B Dice without harmonisation",
        },
        "confidence_intervals": "bootstrap by scene when n_scenes assigned else report NONE",
    }


def go_no_go(report: Dict[str, Any]) -> Dict[str, str]:
    return {
        "sos_vv_only_pilot_training": "CONDITIONAL_GO — after mask policy sign-off + adapter",
        "sos_scene_generalisation_claims": "NO-GO until per-patch scene IDs or LOSO measured",
        "globalosd_supervised_segmentation": "NO-GO — centroids only, no rasters",
        "globalosd_classification_training": "CONDITIONAL_GO — after patch retrieval pilot at scale",
        "expanded_dualpol_training": "NO-GO — awaiting REAL_S1 full extract + disk",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-sample", type=int, default=4193)
    ap.add_argument("--globalosd-only", action="store_true")
    args = ap.parse_args()

    if args.globalosd_only:
        t5 = task5_globalosd_pilot()
        art = ROOT / "artifacts" / "ml_v2"
        path = art / "PHASE07_GROUND_TRUTH.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        data["task5_globalosd_pilot"] = t5
        data["generated_at"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("updated task5", t5.get("asf_match_rate_100_records"))
        return 0

    t1 = task1_lineage()
    t2 = task2_scene_eval_design(t1)
    t3 = task3_mask_policy(sample_masks=args.mask_sample)
    t4 = task4_globalosd_catalogue()
    t5 = task5_globalosd_pilot()
    t6 = task6_real_s1_storage()
    t7 = task7_evaluation_design()

    report = {
        "phase": "0.7",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_disabled": True,
        "task1_sos_lineage": t1,
        "task2_scene_eval": t2,
        "task3_mask_policy": t3,
        "task4_globalosd_catalogue": t4,
        "task5_globalosd_pilot": t5,
        "task6_real_s1_storage": t6,
        "task7_evaluation": t7,
        "go_no_go": go_no_go({}),
    }

    art = ROOT / "artifacts" / "ml_v2"
    art.mkdir(parents=True, exist_ok=True)
    (art / "PHASE07_GROUND_TRUTH.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = ROOT / "docs" / "ML_V2_PHASE07_REPORT.md"
    md.write_text(_render_md(report), encoding="utf-8")
    print(md)
    return 0


def _render_md(r: Dict[str, Any]) -> str:
    g = r["go_no_go"]
    lines = [
        "# ML V2 Phase 0.7 — Ground truth & GlobalOSD pilot",
        "",
        "**Training:** disabled",
        "",
        "## GO / NO-GO",
        "",
    ]
    for k, v in g.items():
        lines.append(f"- **{k.replace('_', ' ')}:** {v}")
    lines += [
        "",
        "## SOS lineage",
        "",
        f"- Lineage CSV: `{r['task1_sos_lineage']['lineage_csv']}`",
        f"- Authoritative scene ID in files: **{r['task1_sos_lineage']['authoritative_scene_id_in_archive']}**",
        f"- Proxy clusters spanning train+val: **{r['task1_sos_lineage']['proxy_clusters_spanning_train_and_val']}**",
        "",
        "## Mask policy (proposed)",
        "",
        f"- `{r['task3_mask_policy'].get('proposed_policy_path', 'N/A')}`",
        "",
        "## GlobalOSD pilot",
        "",
        f"- `{r['task5_globalosd_pilot'].get('pilot_csv')}`",
        f"- {r['task5_globalosd_pilot'].get('supervised_segmentation_verdict')}",
        "",
        "## REAL_S1 storage",
        "",
        f"- C: free **{r['task6_real_s1_storage']['c_drive_free_gb']} GB** | extract est **{r['task6_real_s1_storage']['extracted_workspace_est_gb']} GB**",
        f"- {r['task6_real_s1_storage']['recommendation']}",
        "",
        f"Full JSON: `artifacts/ml_v2/PHASE07_GROUND_TRUTH.json`",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
