"""Single-scene end-to-end check: SNAP-preprocessed GulfOilSAR G01 14FE -> S1_SOFT_GATE -> GeoJSON.

CPU only. No tuning. No G02, TEST, or Part III. Compares predicted georeferenced
polygons against GulfOilSAR 2022 oil and look-alike labels inside the subset.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2
import numpy as np
import tifffile
from shapely import wkb
from shapely.geometry import Polygon, box, mapping
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

from app.services.detection.s1_soft_gate import S1SoftGateDetector

PRODUCT = "S1A_IW_GRDH_1SDV_20220209T024737_20220209T024801_041830_04FABE_14FE"
G02_FORBIDDEN = "S1A_IW_GRDH_1SDV_20220930T135205_20220930T135234_045235_05682E_94EF"
TIF_PATH = Path(
    r"C:\Users\veere\.gemini\antigravity\brain\b07bd4fb-fb66-46cd-8627-cb5bb299bbb2\scratch\14fe_subset_real_s1_parity.tif"
)
GPKG_DIR = REPO / "data" / "datasets" / "gulfofsar"
OUT_DIR = REPO / "reports" / "gulfoilsar_14fe_snap_check_2026-12-27"
BLOCK = 2048
THRESHOLD = 0.50


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def load_gpkg_for_product(gpkg_path: Path, table: str, product: str, clip_geom):
    assert product != G02_FORBIDDEN, "Refusing held-out G02 product"
    con = sqlite3.connect(f"file:{gpkg_path.as_posix()}?mode=ro", uri=True)
    out = []
    for fid, geom in con.execute(f"SELECT fid, geom FROM {table} WHERE source = ?", (product,)):
        parsed = wkb.loads(gpkg_wkb(geom))
        if parsed.intersects(clip_geom):
            out.append({"fid": int(fid), "geom": parsed.intersection(clip_geom), "orig_geom": parsed})
    con.close()
    return out


def block_starts(length: int, size: int) -> list[int]:
    if length <= size:
        return [0]
    return [0, length - size]


def px_to_lonlat(col: float, row: float, mt) -> tuple[float, float]:
    # ModelTransformationTag 4x4 row-major:
    # lon = mt[0]*col + mt[1]*row + mt[3]
    # lat = mt[4]*col + mt[5]*row + mt[7]
    return (
        float(mt[0] * col + mt[1] * row + mt[3]),
        float(mt[4] * col + mt[5] * row + mt[7]),
    )


def lonlat_to_px_poly(geom, mt) -> list[np.ndarray]:
    dx, x0, dy, y0 = mt[0], mt[3], mt[5], mt[7]
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    out = []
    for poly in polys:
        xs, ys = poly.exterior.coords.xy
        cols = (np.asarray(xs) - x0) / dx
        rows = (np.asarray(ys) - y0) / dy
        out.append(np.round(np.c_[cols, rows]).astype(np.int32))
    return out


def mask_to_geojson_features(binary: np.ndarray, probs: np.ndarray, mt, min_area_px: int = 20) -> list[dict]:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    features = []
    comp_id = 0
    for lbl in range(1, num):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < min_area_px:
            continue
        comp_mask = (labels == lbl).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pts = cnt.reshape(-1, 2)
            ring = [px_to_lonlat(float(c), float(r), mt) for c, r in pts]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            if len(ring) < 4:
                continue
            poly = Polygon(ring)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            comp_id += 1
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "component_id": comp_id,
                        "area_px": area_px,
                        "area_approx_km2": round(area_px * 0.0001, 4),
                        "mean_soft_prob": round(float(probs[labels == lbl].mean()), 4),
                        "max_soft_prob": round(float(probs[labels == lbl].max()), 4),
                        "threshold": THRESHOLD,
                        "detector": "S1_SOFT_GATE",
                        "product": PRODUCT,
                        "crs": "EPSG:4326",
                        "georeferenced": True,
                        "note": "single-scene check, not an accuracy benchmark",
                    },
                    "geometry": mapping(poly),
                }
            )
    return features


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert PRODUCT != G02_FORBIDDEN

    with tifffile.TiffFile(TIF_PATH) as tf:
        page = tf.pages[0]
        arr = page.asarray()
        mt = page.tags[34264].value
        assert page.tags[34735].value[-5] == 4326 or 4326 in page.tags[34735].value

    if arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[2] != 2:
        arr = np.transpose(arr, (1, 2, 0))
    arr = arr.astype(np.float32, copy=False)
    h, w, c = arr.shape
    assert c == 2 and h >= BLOCK and w >= BLOCK, f"unexpected shape {arr.shape}"

    # No-data mask: nonfinite or joint-zero (same convention as REAL_S1 scene_norm.py).
    valid = np.isfinite(arr[..., 0]) & np.isfinite(arr[..., 1]) & ~((arr[..., 0] == 0) & (arr[..., 1] == 0))
    # Replace nonfinite with 0.0 (joint-zero) so S1_SOFT_GATE sees valid_mask == False on no-data.
    arr_clean = np.where(valid[..., None], arr, 0.0).astype(np.float32)

    lon_min, lat_max = px_to_lonlat(0, 0, mt)
    lon_max, lat_min = px_to_lonlat(w, h, mt)
    subset_box = box(min(lon_min, lon_max), min(lat_min, lat_max), max(lon_min, lon_max), max(lat_min, lat_max))

    det = S1SoftGateDetector(threshold=THRESHOLD, device="cpu")
    t_load = time.perf_counter()
    det.load_model()
    load_s = time.perf_counter() - t_load
    meta_hashes = {
        k: det.metadata()[k]
        for k in ("s1_checkpoint_sha256", "s1_scene_norm_ref_sha256", "classifier_checkpoint_sha256")
    }

    r_starts = block_starts(h, BLOCK)
    c_starts = block_starts(w, BLOCK)
    prob_sum = np.zeros((h, w), dtype=np.float64)
    prob_cnt = np.zeros((h, w), dtype=np.int32)
    block_probs: list[tuple[int, int, np.ndarray]] = []
    block_records = []

    for bi, (r0, c0) in enumerate([(r, col) for r in r_starts for col in c_starts], start=1):
        sub = arr_clean[r0 : r0 + BLOCK, c0 : c0 + BLOCK, :]
        sub_valid = valid[r0 : r0 + BLOCK, c0 : c0 + BLOCK]
        t0 = time.perf_counter()
        pred = det.predict(sub, threshold=THRESHOLD, georeferenced=False)
        elapsed_s = time.perf_counter() - t0
        p = pred["probs"].astype(np.float32)
        p[~sub_valid] = 0.0
        prob_sum[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += p
        prob_cnt[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += 1
        block_probs.append((r0, c0, p))
        rec = {
            "block": bi,
            "row_start": r0,
            "col_start": c0,
            "valid_fraction": round(float(sub_valid.mean()), 4),
            "scene_proba": pred["scene_proba"],
            "oil_pixels_at_0_50": int((p >= THRESHOLD).sum()),
            "cpu_seconds": round(float(elapsed_s), 3),
        }
        block_records.append(rec)
        print(
            f"block {bi}/{len(r_starts)*len(c_starts)} ({r0},{c0}) "
            f"valid={rec['valid_fraction']:.3f} p_oil={rec['scene_proba']['oil']:.4f} "
            f"px={rec['oil_pixels_at_0_50']} cpu={rec['cpu_seconds']:.2f}s",
            flush=True,
        )

    # Measure seam disagreement on overlapping pixels between adjacent blocks.
    seams = []
    for i in range(len(block_probs)):
        r1, c1, p1 = block_probs[i]
        for j in range(i + 1, len(block_probs)):
            r2, c2, p2 = block_probs[j]
            ov_r0, ov_r1 = max(r1, r2), min(r1 + BLOCK, r2 + BLOCK)
            ov_c0, ov_c1 = max(c1, c2), min(c1 + BLOCK, c2 + BLOCK)
            if ov_r1 <= ov_r0 or ov_c1 <= ov_c0:
                continue
            ov_v = valid[ov_r0:ov_r1, ov_c0:ov_c1]
            if not ov_v.any():
                continue
            a = p1[ov_r0 - r1 : ov_r1 - r1, ov_c0 - c1 : ov_c1 - c1][ov_v]
            b = p2[ov_r0 - r2 : ov_r1 - r2, ov_c0 - c2 : ov_c1 - c2][ov_v]
            diff = np.abs(a - b)
            agree = float(((a >= THRESHOLD) == (b >= THRESHOLD)).mean())
            seams.append(
                {
                    "pair": [i + 1, j + 1],
                    "overlap_pixels": int(ov_v.sum()),
                    "mean_abs_prob_diff": round(float(diff.mean()), 5),
                    "p95_abs_prob_diff": round(float(np.percentile(diff, 95)), 5),
                    "max_abs_prob_diff": round(float(diff.max()), 5),
                    "binary_agreement_0_50": round(agree, 5),
                }
            )

    mean_prob = np.zeros((h, w), dtype=np.float32)
    covered = prob_cnt > 0
    mean_prob[covered] = (prob_sum[covered] / prob_cnt[covered]).astype(np.float32)
    mean_prob[~valid] = 0.0
    binary = (mean_prob >= np.float32(THRESHOLD)).astype(np.uint8)

    # Export georeferenced predicted polygons.
    pred_features = mask_to_geojson_features(binary, mean_prob, mt, min_area_px=20)
    pred_geojson = {
        "type": "FeatureCollection",
        "name": f"MARINeX_S1_SOFT_GATE_{PRODUCT}",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": pred_features,
    }
    (OUT_DIR / "s1_soft_gate_predictions.geojson").write_text(json.dumps(pred_geojson, indent=2), encoding="utf-8")

    # Load GulfOilSAR oil & look-alike labels inside subset.
    oil_labels = load_gpkg_for_product(GPKG_DIR / "training_2022_oil_spill.gpkg", "training_2022_oil_spill", PRODUCT, subset_box)
    look_labels = load_gpkg_for_product(GPKG_DIR / "training_2022_look_alike.gpkg", "training_2022_look_alike", PRODUCT, subset_box)

    label_features = []
    for item in oil_labels:
        label_features.append({"type": "Feature", "properties": {"class": "oil", "fid": item["fid"]}, "geometry": mapping(item["geom"])})
    for item in look_labels:
        label_features.append({"type": "Feature", "properties": {"class": "lookalike", "fid": item["fid"]}, "geometry": mapping(item["geom"])})
    (OUT_DIR / "gulfoilsar_14fe_labels_in_subset.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": label_features}, indent=2), encoding="utf-8"
    )

    # Rasterize oil & look-alike labels on the exact subset grid for pixel comparison.
    oil_mask = np.zeros((h, w), dtype=np.uint8)
    for item in oil_labels:
        for pts in lonlat_to_px_poly(item["geom"], mt):
            cv2.fillPoly(oil_mask, [pts], 1)
    look_mask = np.zeros((h, w), dtype=np.uint8)
    for item in look_labels:
        for pts in lonlat_to_px_poly(item["geom"], mt):
            cv2.fillPoly(look_mask, [pts], 1)

    oil_b = (oil_mask > 0) & valid
    look_b = (look_mask > 0) & valid
    pred_b = (binary > 0) & valid

    tp = int((pred_b & oil_b).sum())
    fp = int((pred_b & ~oil_b).sum())
    fn = int((~pred_b & oil_b).sum())
    fp_on_look = int((pred_b & look_b).sum())

    pred_union = unary_union([Polygon(f["geometry"]["coordinates"][0]).buffer(0) for f in pred_features]) if pred_features else None
    per_oil_poly = []
    for item in oil_labels:
        g = item["geom"].buffer(0)
        hit = bool(pred_union is not None and pred_union.intersects(g))
        inter_area = float(pred_union.intersection(g).area) if hit else 0.0
        per_oil_poly.append(
            {
                "fid": item["fid"],
                "intersects_prediction": hit,
                "label_area_overlap_frac": round(inter_area / max(float(g.area), 1e-12), 4),
            }
        )

    summary = {
        "scope": "single-scene check (NOT an accuracy figure; no tuning)",
        "product": PRODUCT,
        "group": "G01",
        "g02_used": False,
        "test_opened": False,
        "part_iii_opened": False,
        "device": "cpu",
        "model_load_seconds": round(load_s, 3),
        "hashes": meta_hashes,
        "subset_shape_hw": [h, w],
        "subset_bbox_lonlat": [round(lon_min, 6), round(lat_min, 6), round(lon_max, 6), round(lat_max, 6)],
        "valid_fraction": round(float(valid.mean()), 4),
        "threshold": THRESHOLD,
        "blocks": block_records,
        "total_cpu_seconds": round(sum(b["cpu_seconds"] for b in block_records), 3),
        "seams": seams,
        "n_pred_features_min20px": len(pred_features),
        "n_oil_labels_in_subset": len(oil_labels),
        "n_lookalike_labels_in_subset": len(look_labels),
        "pixel_counts_valid_only": {
            "oil_label_px": int(oil_b.sum()),
            "lookalike_label_px": int(look_b.sum()),
            "pred_px": int(pred_b.sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "fp_on_lookalike_px": fp_on_look,
            "precision_single_scene": round(tp / max(tp + fp, 1), 4),
            "recall_single_scene": round(tp / max(tp + fn, 1), 4),
        },
        "per_oil_polygon": per_oil_poly,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
