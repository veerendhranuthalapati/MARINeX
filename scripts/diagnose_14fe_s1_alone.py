"""Diagnose G01 14FE with S1 alone at 0.50 + save side-by-side VV/VH/Labels/S1 figure."""
from __future__ import annotations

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
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

from ml.cascade.infer import load_s1, load_s1_refs, prepare_segmenter_image, reconstruct_map

PRODUCT = "S1A_IW_GRDH_1SDV_20220209T024737_20220209T024801_041830_04FABE_14FE"
TIF_PATH = Path(
    r"C:\Users\veere\.gemini\antigravity\brain\b07bd4fb-fb66-46cd-8627-cb5bb299bbb2\scratch\14fe_subset_real_s1_parity.tif"
)
GPKG_DIR = REPO / "data" / "datasets" / "gulfofsar"
OUT_DIR = REPO / "reports" / "gulfoilsar_11scene_snap_diag_2026-12-27"
BLOCK = 2048
THRESHOLD = 0.50


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def load_labels(gpkg: Path, table: str, clip_geom):
    con = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro", uri=True)
    out = []
    for fid, geom in con.execute(f"SELECT fid, geom FROM {table} WHERE source = ?", (PRODUCT,)):
        p = wkb.loads(gpkg_wkb(geom))
        if p.intersects(clip_geom):
            out.append({"fid": int(fid), "geom": p.intersection(clip_geom)})
    con.close()
    return out


def lonlat_to_px(geom, mt):
    dx, x0, dy, y0 = mt[0], mt[3], mt[5], mt[7]
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    res = []
    for poly in polys:
        xs, ys = poly.exterior.coords.xy
        cols = (np.asarray(xs) - x0) / dx
        rows = (np.asarray(ys) - y0) / dy
        res.append(np.round(np.c_[cols, rows]).astype(np.int32))
    return res


def stretch_gray(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(band[valid], [2, 98])
    norm = np.clip((band - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    u8[~valid] = 0
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffFile(TIF_PATH) as tf:
        arr = tf.pages[0].asarray().astype(np.float32)
        mt = tf.pages[0].tags[34264].value
    if arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[2] != 2:
        arr = np.transpose(arr, (1, 2, 0))
    h, w, _ = arr.shape
    valid = np.isfinite(arr[..., 0]) & np.isfinite(arr[..., 1]) & ~((arr[..., 0] == 0) & (arr[..., 1] == 0))
    arr_clean = np.where(valid[..., None], arr, 0.0).astype(np.float32)

    s1 = load_s1("cpu")
    refs = load_s1_refs()
    r_starts = [0] if h <= BLOCK else [0, h - BLOCK]
    c_starts = [0] if w <= BLOCK else [0, w - BLOCK]
    psum = np.zeros((h, w), dtype=np.float64)
    pcnt = np.zeros((h, w), dtype=np.int32)
    t0 = time.perf_counter()
    for r0 in r_starts:
        for c0 in c_starts:
            sub = np.clip(arr_clean[r0 : r0 + BLOCK, c0 : c0 + BLOCK, :], -50.0, 10.0)
            prep = prepare_segmenter_image(sub, "s1", refs)
            prob = reconstruct_map(s1, prep, device="cpu", batch_size=8)
            sub_v = valid[r0 : r0 + BLOCK, c0 : c0 + BLOCK]
            prob[~sub_v] = 0.0
            psum[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += prob
            pcnt[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += 1
    cpu_s = time.perf_counter() - t0
    s1_prob = np.zeros((h, w), dtype=np.float32)
    s1_prob[pcnt > 0] = (psum[pcnt > 0] / pcnt[pcnt > 0]).astype(np.float32)
    s1_prob[~valid] = 0.0
    s1_bin = (s1_prob >= np.float32(THRESHOLD)) & valid

    lon0, lat1 = float(mt[3]), float(mt[7])
    lon1, lat0 = float(mt[0] * w + mt[3]), float(mt[5] * h + mt[7])
    clip_box = box(min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1))
    oil_labels = load_labels(GPKG_DIR / "training_2022_oil_spill.gpkg", "training_2022_oil_spill", clip_box)
    look_labels = load_labels(GPKG_DIR / "training_2022_look_alike.gpkg", "training_2022_look_alike", clip_box)

    oil_mask = np.zeros((h, w), dtype=np.uint8)
    per_oil = []
    for item in oil_labels:
        single = np.zeros((h, w), dtype=np.uint8)
        for pts in lonlat_to_px(item["geom"], mt):
            cv2.fillPoly(oil_mask, [pts], 1)
            cv2.fillPoly(single, [pts], 1)
        sb = (single > 0) & valid
        area = int(sb.sum())
        hit = int((sb & s1_bin).sum())
        per_oil.append({
            "fid": item["fid"],
            "valid_px": area,
            "s1_tp_px": hit,
            "coverage_frac": round(hit / max(area, 1), 4),
            "mean_s1_prob": round(float(s1_prob[sb].mean()), 4) if area else None,
            "max_s1_prob": round(float(s1_prob[sb].max()), 4) if area else None,
        })

    look_mask = np.zeros((h, w), dtype=np.uint8)
    for item in look_labels:
        for pts in lonlat_to_px(item["geom"], mt):
            cv2.fillPoly(look_mask, [pts], 1)

    oil_b = (oil_mask > 0) & valid
    look_b = (look_mask > 0) & valid
    tp = int((s1_bin & oil_b).sum())
    fp = int((s1_bin & ~oil_b).sum())
    fn = int((~s1_bin & oil_b).sum())
    fp_look = int((s1_bin & look_b).sum())

    res = {
        "product": PRODUCT,
        "cpu_seconds": round(cpu_s, 3),
        "threshold": THRESHOLD,
        "valid_px": int(valid.sum()),
        "oil_label_px": int(oil_b.sum()),
        "lookalike_label_px": int(look_b.sum()),
        "s1_alone_pred_px": int(s1_bin.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fp_on_lookalike_px": fp_look,
        "lookalike_fpr_px": round(fp_look / max(int(look_b.sum()), 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "per_oil_polygon": per_oil,
    }
    (OUT_DIR / "14fe_s1_alone.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

    # Build 2x2 diagnostic figure (downsampled 3x for readability)
    scale = 3
    tw, th = w // scale, h // scale
    def ds(im):
        return cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)

    vv_img = ds(stretch_gray(arr_clean[..., 1], valid))
    vh_img = ds(stretch_gray(arr_clean[..., 0], valid))

    lbl_img = vv_img.copy()
    oil_ds = cv2.resize(oil_mask, (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    look_ds = cv2.resize(look_mask, (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    lbl_img[look_ds] = (0.45 * lbl_img[look_ds] + 0.55 * np.array([255, 190, 40])).astype(np.uint8)  # cyan/blue = lookalike
    lbl_img[oil_ds] = (0.25 * lbl_img[oil_ds] + 0.75 * np.array([40, 60, 255])).astype(np.uint8)     # red = oil

    prob_u8 = np.clip(s1_prob * 255.0, 0, 255).astype(np.uint8)
    s1_heat = ds(cv2.applyColorMap(prob_u8, cv2.COLORMAP_INFERNO))
    s1_bin_ds = cv2.resize(s1_bin.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    # Draw green contour of oil GT and cyan contour of lookalike GT on top of S1 heatmap
    for mask_ds, col in ((look_ds, (255, 220, 0)), (oil_ds, (0, 255, 0))):
        cnts, _ = cv2.findContours(mask_ds.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(s1_heat, cnts, -1, col, 2)

    pad = 40
    canvas = np.full((th * 2 + pad * 3, tw * 2 + 30, 3), 24, dtype=np.uint8)
    panels = [
        (0, 0, vv_img, "VV (dB, SNAP Refined Lee)"),
        (0, 1, vh_img, "VH (dB, SNAP Refined Lee)"),
        (1, 0, lbl_img, "Labels: RED=Oil (2 polys) | CYAN=Look-alike (12 polys)"),
        (1, 1, s1_heat, f"S1 alone prob (TP={tp:,} FP={fp:,} FN={fn:,} LookFP={fp_look:,})"),
    ]
    for r, c, im, title in panels:
        y0 = pad + r * (th + pad)
        x0 = 10 + c * (tw + 10)
        canvas[y0 : y0 + th, x0 : x0 + tw] = im
        cv2.putText(canvas, title, (x0 + 4, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    out_png = OUT_DIR / "14fe_s1_diagnosis.png"
    cv2.imwrite(str(out_png), canvas)
    print("Saved figure:", out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
