"""
Blob-level feasibility: stage-1 segmenter + CPU blob classifier (no NN training).
Outputs under $MARINEX_DATA_ROOT/_blob_feas/; report reports/blob_feasibility_<date>.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _Tee:
    def __init__(self, path: Path):
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8")

    def write(self, msg: str) -> None:
        sys.__stdout__.write(msg)
        sys.__stdout__.flush()
        self._fh.write(msg)
        self._fh.flush()

    def flush(self) -> None:
        sys.__stdout__.flush()
        self._fh.flush()

from ml.data.real import storage
from ml.data.real.dataset import (
    available_rows,
    load_npz_member,
    normalize_raster,
    stable_tile_meta,
    tile_coords,
)
from ml.evaluation.metrics import compute_pixel_metrics
from ml.models.registry import build_model

BACKGROUND = 0
LOOKALIKE = 1
OIL = 2
EXCLUDED_LABEL = -1

RUNS = ("full_20261105_slow_seed42", "20261105_a2_hardneg_seed42")
FORBIDDEN_SPLITS = frozenset({"TEST", "LOCKED_TEST"})
BLOB_SEED = 42
TRAIN_PER_CLASS = 150
MAX_BLOBS = 30
MIN_BLOB_AREA = 10
BATCH_TILES = 32
SANITY_ATOL_DICE = 0.015
SANITY_ATOL_IOU = 0.015

# Section 6 — fixed before results
VERDICT_GO_AUROC = 0.80
VERDICT_GO_GAIN = 0.10
VERDICT_GO_SHORTCUT_MAX = 0.65
VERDICT_GO_TRAINVAL_MIN = 0.75
VERDICT_MARGINAL_AUROC_LO = 0.70
VERDICT_MARGINAL_GAIN_LO = 0.05
VERDICT_MARGINAL_SHORTCUT_LO = 0.65
VERDICT_MARGINAL_SHORTCUT_HI = 0.75
VERDICT_NOGO_AUROC = 0.70
VERDICT_NOGO_SHORTCUT = 0.75
VERDICT_MIN_LOOKALIKE_BLOBS = 200
VERDICT_CLASSIFIER = "hgb"
OIL_OVERLAP_STRICT = 0.5
OIL_OVERLAP_LENIENT = 0.1
CROP_MARGIN_PX = 20

BLOB_FEATURE_NAMES = [
    "area", "perimeter", "bbox_h", "bbox_w", "eccentricity", "elongation", "solidity",
    "dist_edge_px",
    "vv_mean", "vv_std", "vv_min", "vh_mean", "vh_std", "vh_min", "vv_vh_mean",
    "ring_vv_mean", "ring_vv_std", "ring_vh_mean", "ring_vh_std",
    "contrast_vv", "contrast_vh", "contrast_vv_vh",
    "edge_grad_vv",
    "prob_mean", "prob_max",
]

SCENE_STATS_COLS = [
    "nodata_fraction", "vv_mean", "vv_std", "vv_p5", "vv_p50", "vv_p95",
    "vh_mean", "vh_std", "vh_p5", "vh_p50", "vh_p95",
]

CONTEXT_ONLY_FEATURES = {
    "area", "perimeter", "bbox_h", "bbox_w", "eccentricity", "elongation", "solidity",
    "dist_edge_px", "contrast_vv", "contrast_vh", "contrast_vv_vh", "edge_grad_vv",
    "prob_mean", "prob_max",
}


def _load_pair(row) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        if str(row.image_abs_path).endswith(".npz"):
            img = load_npz_member(row.image_abs_path, "img.npy", dtype=np.float32)
            mask = load_npz_member(row.image_abs_path, "mask.npy", dtype=np.uint8)
        else:
            import tifffile
            with tifffile.TiffFile(row.image_abs_path, mode="r") as tf:
                img = np.asarray(tf.asarray(), dtype=np.float32)
            if img.ndim == 3 and img.shape[0] in (1, 2) and img.shape[1] > img.shape[2]:
                img = img.transpose(1, 2, 0)
            with tifffile.TiffFile(storage.abspath(row.mask_rel_path), mode="r") as tf:
                mask = np.asarray(tf.asarray(), dtype=np.uint8)
        return normalize_raster(img), mask
    except Exception:
        return None, None


@torch.no_grad()
def stitch_probs(model: nn.Module, img: np.ndarray, tile: int, device: torch.device) -> np.ndarray:
    h, w = img.shape[:2]
    prob = np.zeros((h, w), dtype=np.float32)
    patches, coords = [], []
    with torch.inference_mode():
        for y1, y2, x1, x2 in tile_coords(h, w, tile):
            patches.append(img[y1:y2, x1:x2].transpose(2, 0, 1))
            coords.append((y1, y2, x1, x2))
            if len(patches) < BATCH_TILES:
                continue
            xt = torch.from_numpy(np.stack(patches, axis=0)).float().to(device)
            outs = torch.sigmoid(model(xt)).detach().cpu().numpy()
            for o, (y1, y2, x1, x2) in zip(outs, coords, strict=True):
                prob[y1:y2, x1:x2] = o
            patches, coords = [], []
        if patches:
            xt = torch.from_numpy(np.stack(patches, axis=0)).float().to(device)
            outs = torch.sigmoid(model(xt)).detach().cpu().numpy()
            for o, (y1, y2, x1, x2) in zip(outs, coords, strict=True):
                prob[y1:y2, x1:x2] = o
    return prob


def load_run(run_id: str) -> Tuple[nn.Module, dict, float, int, int]:
    edir = ROOT / "experiments/real_s1" / run_id
    cfg = yaml.safe_load((edir / "config.yaml").read_text(encoding="utf-8"))
    mj = json.loads((edir / "metrics.json").read_text(encoding="utf-8"))
    best = mj["best"]
    thr = float(best.get("selected_threshold") or best.get("report_threshold", 0.5))
    tile = int(cfg.get("tile", 256))
    bf = int(cfg["model"]["base_features"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(edir / "checkpoints/checkpoint_best.pt", map_location=device, weights_only=False)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=bf)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg, thr, tile, bf


def assert_split_allowed(split_map: dict, sample_id: str) -> str:
    sp = split_map[sample_id]
    if sp in FORBIDDEN_SPLITS:
        raise SystemExit("FORBIDDEN split %s for %s" % (sp, sample_id))
    if sp not in ("TRAIN", "VAL"):
        raise SystemExit("unexpected split %s" % sp)
    return sp


def scene_stats(img: np.ndarray) -> dict:
    vv, vh = img[..., 0].astype(np.float64), img[..., 1].astype(np.float64)
    nodata = ((vv <= -49.9) & (vh <= -49.9)) | np.isnan(vv) | np.isnan(vh)
    nodata_fraction = float(nodata.mean())
    vv_v, vh_v = vv[~nodata], vh[~nodata]
    if vv_v.size == 0:
        vv_v, vh_v = vv.ravel(), vh.ravel()
    def pct(a, p):
        return float(np.percentile(a, p))
    return {
        "nodata_fraction": nodata_fraction,
        "vv_mean": float(vv_v.mean()), "vv_std": float(vv_v.std()),
        "vv_p5": pct(vv_v, 5), "vv_p50": pct(vv_v, 50), "vv_p95": pct(vv_v, 95),
        "vh_mean": float(vh_v.mean()), "vh_std": float(vh_v.std()),
        "vh_p5": pct(vh_v, 5), "vh_p50": pct(vh_v, 50), "vh_p95": pct(vh_v, 95),
    }


def extract_blobs(pred_bin: np.ndarray, prob: np.ndarray, top_k: int = MAX_BLOBS):
    """Return list of (label_id, local_mask, y0, x0, h, w, area, prob_sum)."""
    num, labels = cv2.connectedComponents(pred_bin.astype(np.uint8), connectivity=8)
    if num <= 1:
        return [], 0
    flat_lab = labels.ravel()
    flat_pr = prob.ravel()
    prob_sums = np.bincount(flat_lab, weights=flat_pr, minlength=num)
    stats = np.bincount(flat_lab, minlength=num)
    blobs = []
    for lid in range(1, num):
        area = int(stats[lid])
        if area < MIN_BLOB_AREA:
            continue
        ys, xs = np.where(labels == lid)
        y0, x0 = int(ys.min()), int(xs.min())
        h, w = int(ys.max() - y0 + 1), int(xs.max() - x0 + 1)
        local_mask = labels[y0: y0 + h, x0: x0 + w] == lid
        blobs.append((lid, local_mask, y0, x0, h, w, area, float(prob_sums[lid])))
    blobs.sort(key=lambda x: -x[7])
    dropped = max(0, len(blobs) - top_k)
    return blobs[:top_k], dropped


def gt_components(mask: np.ndarray) -> List[np.ndarray]:
    gbin = (mask > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(gbin, connectivity=8)
    out = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB_AREA:
            out.append(labels == i)
    return out


def count_gt_without_blob(gt_comps: List[np.ndarray], blob_masks: List[np.ndarray]) -> int:
    if not gt_comps:
        return 0
    n = 0
    for gc in gt_comps:
        if not any(np.any(gc & bm) for bm in blob_masks):
            n += 1
    return n


def oil_overlap_fraction(blob_mask: np.ndarray, mask: np.ndarray, y0: int, x0: int) -> float:
    gt = mask[y0: y0 + blob_mask.shape[0], x0: x0 + blob_mask.shape[1]] > 0
    area = float(blob_mask.sum())
    if area <= 0:
        return 0.0
    return float((blob_mask & gt).sum()) / area


def blob_label(klass: str, overlap_frac: float, min_overlap: float) -> int:
    if klass == "lookalike":
        return LOOKALIKE
    if klass == "no_oil":
        return BACKGROUND
    if klass == "oil":
        return OIL if overlap_frac >= min_overlap else EXCLUDED_LABEL
    raise ValueError(klass)


def blob_features(img: np.ndarray, prob: np.ndarray, pred_bin: np.ndarray,
                  local_mask: np.ndarray, y0: int, x0: int) -> dict:
    H, W = img.shape[:2]
    m = CROP_MARGIN_PX
    cy1, cx1 = max(0, y0 - m), max(0, x0 - m)
    cy2, cx2 = min(H, y0 + local_mask.shape[0] + m), min(W, x0 + local_mask.shape[1] + m)
    img_c = img[cy1:cy2, cx1:cx2]
    prob_c = prob[cy1:cy2, cx1:cx2]
    pred_c = pred_bin[cy1:cy2, cx1:cx2]
    ly, lx = y0 - cy1, x0 - cx1
    blob_mask = np.zeros(img_c.shape[:2], dtype=np.uint8)
    blob_mask[ly: ly + local_mask.shape[0], lx: lx + local_mask.shape[1]] = local_mask.astype(np.uint8)
    h, w = H, W
    vv, vh = img_c[..., 0], img_c[..., 1]
    area = int(local_mask.sum())
    bm = blob_mask.astype(np.uint8)
    contours, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        perimeter = float(cv2.arcLength(contours[0], True))
        hull = cv2.convexHull(contours[0])
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = area / hull_area
        x, y, bw, bh = cv2.boundingRect(contours[0])
    else:
        perimeter, solidity = 0.0, 1.0
        bh, bw = local_mask.shape
    M = cv2.moments(bm)
    if M["m00"] > 0:
        mu20 = M["mu20"] / M["m00"]
        mu02 = M["mu02"] / M["m00"]
        mu11 = M["mu11"] / M["m00"]
        common = math.sqrt(4 * mu11 * mu11 + (mu20 - mu02) ** 2)
        major = 2 * math.sqrt(max(0.0, mu20 + mu02 + common))
        minor = 2 * math.sqrt(max(0.0, mu20 + mu02 - common))
        eccentricity = math.sqrt(max(0.0, 1.0 - (minor / max(major, 1e-9)) ** 2))
        elongation = major / max(minor, 1e-9)
    else:
        eccentricity, elongation = 0.0, 1.0
    gys, gxs = np.where(local_mask)
    dist_edge = float(min(
        y0 + gys.min(), x0 + gxs.min(),
        h - 1 - (y0 + gys.max()), w - 1 - (x0 + gxs.max())))

    bbool = bm.astype(bool)
    inside_vv, inside_vh = vv[bbool], vh[bbool]
    inside_prob = prob_c[bbool]
    vv_vh = inside_vv - inside_vh

    outer = ndimage.binary_dilation(bm, iterations=15)
    inner = ndimage.binary_dilation(bm, iterations=3)
    ring = outer & ~inner & ~pred_c.astype(bool)
    if ring.any():
        ring_vv, ring_vh = vv[ring], vh[ring]
    else:
        ring_vv, ring_vh = inside_vv, inside_vh

    gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_grad = float(grad[bbool].mean()) if area else 0.0

    return {
        "area": area, "perimeter": perimeter, "bbox_h": bh, "bbox_w": bw,
        "eccentricity": eccentricity, "elongation": elongation, "solidity": solidity,
        "dist_edge_px": dist_edge,
        "vv_mean": float(inside_vv.mean()), "vv_std": float(inside_vv.std()),
        "vv_min": float(inside_vv.min()),
        "vh_mean": float(inside_vh.mean()), "vh_std": float(inside_vh.std()),
        "vh_min": float(inside_vh.min()),
        "vv_vh_mean": float(vv_vh.mean()),
        "ring_vv_mean": float(ring_vv.mean()), "ring_vv_std": float(ring_vv.std()),
        "ring_vh_mean": float(ring_vh.mean()), "ring_vh_std": float(ring_vh.std()),
        "contrast_vv": float(inside_vv.mean() - ring_vv.mean()),
        "contrast_vh": float(inside_vh.mean() - ring_vh.mean()),
        "contrast_vv_vh": float(vv_vh.mean() - (ring_vv - ring_vh).mean()),
        "edge_grad_vv": edge_grad,
        "prob_mean": float(inside_prob.mean()), "prob_max": float(inside_prob.max()),
    }


def train_subsample(rows: List, split_map: dict, per_class: int, seed: int) -> List:
    by_klass = defaultdict(list)
    for r in rows:
        if split_map.get(r.sample_id) != "TRAIN":
            continue
        by_klass[r.klass].append(r)
    out = []
    rng = random.Random(seed)
    for klass in ("oil", "lookalike", "no_oil"):
        pool = sorted(by_klass[klass], key=lambda x: x.sample_id)
        by_parent: Dict[str, List] = defaultdict(list)
        for r in pool:
            by_parent[r.parent_scene_id].append(r)
        parents = sorted(by_parent.keys())
        picks: List = []
        for pid in parents:
            picks.append(rng.choice(sorted(by_parent[pid], key=lambda x: x.sample_id)))
        remaining = [r for r in pool if r not in picks]
        rng.shuffle(remaining)
        while len(picks) < per_class and remaining:
            picks.append(remaining.pop())
        out.extend(picks[:per_class])
    return out


def done_scenes(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {r["sample_id"] + "|" + r["run"] + "|" + str(r["threshold"])
                for r in csv.DictReader(fh)}


def done_blob_keys(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {"|".join((r["sample_id"], r["run"], r["threshold"], r["blob_id"]))
                for r in csv.DictReader(fh)}


def pixel_counts_scene(mask: np.ndarray, pred_bin: np.ndarray) -> Tuple[int, int, int, int]:
    t = mask > 0
    p = pred_bin.astype(bool)
    return (
        int((t & p).sum()),
        int((~t & p).sum()),
        int((t & ~p).sum()),
        int((~t & ~p).sum()),
    )


def sanity_from_scene_rows(rows: List[dict], ref: dict, thr: float) -> dict:
    if not rows:
        return {"ok": False, "reason": "no VAL scene rows"}
    tp = sum(int(r.get("val_tp", 0) or 0) for r in rows)
    fp = sum(int(r.get("val_fp", 0) or 0) for r in rows)
    fn = sum(int(r.get("val_fn", 0) or 0) for r in rows)
    tn = sum(int(r.get("val_tn", 0) or 0) for r in rows)
    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-7)
    iou = tp / max(tp + fp + fn, 1e-7)
    ref_dice = float(ref["dice"])
    ref_iou = float(ref["iou"])
    ok = abs(dice - ref_dice) <= SANITY_ATOL_DICE and abs(iou - ref_iou) <= SANITY_ATOL_IOU
    return {
        "n_scenes": len(rows), "dice": dice, "iou": iou,
        "ref_dice": ref_dice, "ref_iou": ref_iou, "ok": ok, "thr": thr,
    }


def sanity_check(model, rows, split_map, tile, thr, ref: dict, device) -> dict:
    samples = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    tp = fp = fn = tn = 0
    n_scenes = 0
    for i, r in enumerate(samples):
        img, mask = _load_pair(r)
        if img is None:
            continue
        prob = stitch_probs(model, img, tile, device)
        if (i + 1) % 25 == 0 or (i + 1) == len(samples):
            print("sanity %d/%d %s" % (i + 1, len(samples), r.sample_id), flush=True)
        t = (mask > 0).ravel()
        p = (prob >= thr).astype(np.uint8).ravel()
        tp += int(((t == 1) & (p == 1)).sum())
        fp += int(((t == 0) & (p == 1)).sum())
        fn += int(((t == 1) & (p == 0)).sum())
        tn += int(((t == 0) & (p == 0)).sum())
        n_scenes += 1
    met = {
        "dice": (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-7),
        "iou": tp / max(tp + fp + fn, 1e-7),
    }
    ref_dice = float(ref.get("dice", ref.get("global", {}).get("dice", ref.get("val_dice", 0))))
    ref_iou = float(ref.get("iou", ref.get("global", {}).get("iou", 0)))
    if "global" in ref:
        ref_dice = float(ref["global"]["dice"])
        ref_iou = float(ref["global"]["iou"])
    ok = abs(met["dice"] - ref_dice) <= SANITY_ATOL_DICE and abs(met["iou"] - ref_iou) <= SANITY_ATOL_IOU
    return {
        "n_scenes": n_scenes, "dice": met["dice"], "iou": met["iou"],
        "ref_dice": ref_dice, "ref_iou": ref_iou, "ok": ok,
        "thr": thr,
    }


def extract_phase(out_dir: Path, scenes: List, runs_thrs: List[Tuple[str, float, nn.Module, int]],
                  split_map: dict, low_thr: float, device):
    scene_path = out_dir / "scenes.csv"
    blob_path = out_dir / "blobs.csv"
    done = done_scenes(scene_path)
    blob_done = done_blob_keys(blob_path)
    scene_cols = (
        ["sample_id", "parent_scene_id", "split", "class", "run", "threshold",
         "max_prob", "mean_prob", "n_blobs_ge10px", "largest_blob_area",
         "predicted_area", "gt_positive_pixels", "gt_components",
         "gt_components_with_no_blob", "blobs_dropped", "oil_blobs_excluded",
         "oil_blobs_total", "val_tp", "val_fp", "val_fn", "val_tn"] + SCENE_STATS_COLS
    )
    blob_cols = (
        ["sample_id", "parent_scene_id", "split", "class", "run", "threshold",
         "blob_id", "y0", "x0", "oil_overlap_frac", "label"] + BLOB_FEATURE_NAMES
    )
    if not scene_path.exists():
        with scene_path.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(scene_cols)
        with blob_path.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(blob_cols)

    def full_blob_masks(blobs, mask):
        masks = []
        for item in blobs:
            _, lmask, y0, x0, h, w, _, _ = item
            full = np.zeros(mask.shape, dtype=bool)
            full[y0: y0 + h, x0: x0 + w] = lmask
            masks.append(full)
        return masks

    for r in scenes:
        sp = assert_split_allowed(split_map, r.sample_id)
        img, mask = _load_pair(r)
        if img is None:
            continue
        stats = scene_stats(img)
        gt_comps = gt_components(mask)
        for run_id, sel_thr, model, tile in runs_thrs:
            thrs = (sel_thr, low_thr)
            if all(r.sample_id + "|" + run_id + "|" + str(t) in done for t in thrs):
                continue
            t0 = time.perf_counter()
            prob = stitch_probs(model, img, tile, device)
            for thr in thrs:
                key = r.sample_id + "|" + run_id + "|" + str(thr)
                if key in done:
                    continue
                pred_bin = prob >= thr
                blobs, dropped = extract_blobs(pred_bin, prob)
                blob_masks = full_blob_masks(blobs, mask)
                gt_miss = count_gt_without_blob(gt_comps, blob_masks)
                oil_ex, oil_tot = 0, 0
                rows_blob = []
                for lid, lmask, y0, x0, h, w, area, _psum in blobs:
                    bkey = "|".join((r.sample_id, run_id, str(thr), str(lid)))
                    ovl = oil_overlap_fraction(lmask, mask, y0, x0) if r.klass == "oil" else 0.0
                    lab = blob_label(r.klass, ovl, OIL_OVERLAP_STRICT)
                    if r.klass == "oil":
                        oil_tot += 1
                        if lab == EXCLUDED_LABEL:
                            oil_ex += 1
                    if lab == EXCLUDED_LABEL:
                        continue
                    if bkey in blob_done:
                        continue
                    feats = blob_features(img, prob, pred_bin, lmask, y0, x0)
                    rows_blob.append([r.sample_id, r.parent_scene_id, sp, r.klass, run_id, thr,
                                      lid, y0, x0, round(ovl, 6), lab] + [feats[k] for k in BLOB_FEATURE_NAMES])
                areas = [b[6] for b in blobs]
                vtp = vfp = vfn = vtn = ""
                if sp == "VAL" and thr == sel_thr:
                    vtp, vfp, vfn, vtn = pixel_counts_scene(mask, pred_bin)
                scene_row = [
                    r.sample_id, r.parent_scene_id, sp, r.klass, run_id, thr,
                    float(prob.max()), float(prob.mean()),
                    len(blobs), max(areas) if areas else 0,
                    int(pred_bin.sum()), int((mask > 0).sum()), len(gt_comps), gt_miss,
                    dropped, oil_ex, oil_tot, vtp, vfp, vfn, vtn,
                ] + [stats[k] for k in SCENE_STATS_COLS]
                with scene_path.open("a", encoding="utf-8", newline="") as fh:
                    csv.writer(fh).writerow(scene_row)
                if rows_blob:
                    with blob_path.open("a", encoding="utf-8", newline="") as fh:
                        csv.writer(fh).writerows(rows_blob)
                    for row in rows_blob:
                        blob_done.add("|".join(str(row[i]) for i in (0, 4, 5, 6)))
                done.add(key)
                print("extract", run_id, thr, r.sample_id,
                      "%.1fs" % (time.perf_counter() - t0), flush=True)


def canonical_scene_cols() -> List[str]:
    return (
        ["sample_id", "parent_scene_id", "split", "class", "run", "threshold",
         "max_prob", "mean_prob", "n_blobs_ge10px", "largest_blob_area",
         "predicted_area", "gt_positive_pixels", "gt_components",
         "gt_components_with_no_blob", "blobs_dropped", "oil_blobs_excluded",
         "oil_blobs_total", "val_tp", "val_fp", "val_fn", "val_tn"] + SCENE_STATS_COLS
    )


def canonical_blob_cols() -> List[str]:
    return (
        ["sample_id", "parent_scene_id", "split", "class", "run", "threshold",
         "blob_id", "y0", "x0", "oil_overlap_frac", "label"] + BLOB_FEATURE_NAMES
    )


def _normalize_blob_row(row: List[str], ncol: int) -> Optional[List[str]]:
    """Map legacy widths onto canonical blob columns."""
    if len(row) == ncol:
        return row
    if len(row) == ncol - 2:
        # legacy: blob_id, oil_overlap_frac, label (no y0/x0)
        return row[:7] + ["", ""] + row[7:]
    if len(row) == ncol - 1:
        return row + [""]
    return None


def repair_csv_integrity(out_dir: Path) -> dict:
    """Dedupe and fix headers after interrupted or duplicate writers."""
    scene_path = out_dir / "scenes.csv"
    blob_path = out_dir / "blobs.csv"
    scene_cols = canonical_scene_cols()
    blob_cols = canonical_blob_cols()
    report: Dict[str, Any] = {}
    if scene_path.exists():
        raw = list(csv.reader(scene_path.open(encoding="utf-8", newline="")))
        header, rows = raw[0], raw[1:]
        bad_w = sum(1 for r in rows if len(r) != len(scene_cols))
        seen = {}
        for r in rows:
            if len(r) != len(scene_cols):
                continue
            key = (r[0], r[4], r[5])
            seen[key] = r
        deduped = list(seen.values())
        with scene_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(scene_cols)
            w.writerows(deduped)
        report["scenes"] = {
            "before": len(rows), "after": len(deduped),
            "bad_width": bad_w, "header_cols": len(header),
        }
    if blob_path.exists():
        raw = list(csv.reader(blob_path.open(encoding="utf-8", newline="")))
        _header, rows = raw[0], raw[1:]
        ncol = len(blob_cols)
        normed, skipped = [], 0
        for r in rows:
            n = _normalize_blob_row(r, ncol)
            if n is None:
                skipped += 1
                continue
            normed.append(n)
        seen_b = {}
        for r in normed:
            key = (r[0], r[4], r[5], r[6])
            seen_b[key] = r
        deduped = list(seen_b.values())
        with blob_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(blob_cols)
            w.writerows(deduped)
        report["blobs"] = {
            "before": len(rows), "after": len(deduped),
            "skipped_width": skipped, "canonical_cols": ncol,
        }
    return report


def read_scenes(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def scene_flagged_rate(scene_rows: List[dict], split_name: str) -> Dict[str, float]:
    by: Dict[str, List[float]] = defaultdict(list)
    seen = set()
    for row in scene_rows:
        if row["split"] != split_name:
            continue
        sid = row["sample_id"]
        if sid in seen:
            continue
        seen.add(sid)
        flagged = float(row["n_blobs_ge10px"]) >= 1.0
        by[row["class"]].append(1.0 if flagged else 0.0)
    return {k: float(np.mean(v)) if v else float("nan") for k, v in by.items()}


def stage1_scene_auroc(rows: List[dict], neg_class: str) -> Dict[str, float]:
    scores, labels, areas = [], [], []
    for sid in sorted({r["sample_id"] for r in rows}):
        sub = [r for r in rows if r["sample_id"] == sid]
        k = sub[0]["class"]
        if k not in ("oil", neg_class):
            continue
        labels.append(1 if k == "oil" else 0)
        scores.append(float(sub[0]["max_prob"]))
        areas.append(float(sub[0]["largest_blob_area"]))
    if len(set(labels)) < 2:
        return {"max_prob_auroc": float("nan"), "largest_blob_auroc": float("nan")}
    return {
        "max_prob_auroc": float(roc_auc_score(labels, scores)),
        "largest_blob_auroc": float(roc_auc_score(labels, areas)),
    }


def clf_factory_hgb():
    return HistGradientBoostingClassifier(max_iter=250, class_weight="balanced", random_state=42)


def clf_factory_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))


def scene_oil_vs_lookalike_auroc(
    scenes_subset: List[dict],
    rows_te: List[dict],
    oil_scores: np.ndarray,
) -> float:
    """Every oil/lookalike scene in scenes_subset gets max P(oil) over blobs, else 0."""
    by_scene: Dict[str, float] = defaultdict(float)
    for r, sc in zip(rows_te, oil_scores):
        by_scene[r["sample_id"]] = max(by_scene[r["sample_id"]], float(sc))
    labels, scores = [], []
    seen = set()
    for row in scenes_subset:
        sid = row["sample_id"]
        if sid in seen or row["class"] not in ("oil", "lookalike"):
            continue
        seen.add(sid)
        labels.append(1 if row["class"] == "oil" else 0)
        scores.append(by_scene.get(sid, 0.0))
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def stage1_auroc_all_val(scenes_val: List[dict], neg: str) -> Dict[str, float]:
    labels, max_p, area = [], [], []
    seen = set()
    for row in scenes_val:
        sid = row["sample_id"]
        if sid in seen:
            continue
        seen.add(sid)
        k = row["class"]
        if k not in ("oil", neg):
            continue
        labels.append(1 if k == "oil" else 0)
        max_p.append(float(row["max_prob"]))
        area.append(float(row["largest_blob_area"]))
    if len(set(labels)) < 2:
        return {"max_prob_auroc": float("nan"), "largest_blob_auroc": float("nan")}
    return {
        "max_prob_auroc": float(roc_auc_score(labels, max_p)),
        "largest_blob_auroc": float(roc_auc_score(labels, area)),
    }


def _unique_groups(groups: np.ndarray) -> np.ndarray:
    seen, out = set(), []
    for g in groups:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return np.array(out, dtype=object)


def grouped_index_folds(groups: np.ndarray, n_splits: int, seed: int):
    ug = list(_unique_groups(groups))
    n_splits = min(n_splits, max(2, len(ug)))
    rng = np.random.RandomState(seed)
    rng.shuffle(ug)
    folds = np.array_split(ug, n_splits)
    for fg in folds:
        te_set = set(fg)
        te = np.array([i for i, g in enumerate(groups) if g in te_set], dtype=np.int64)
        tr = np.array([i for i, g in enumerate(groups) if g not in te_set], dtype=np.int64)
        if te.size and tr.size:
            yield tr, te


def shuffle_scene_labels(rows: List[dict], y: np.ndarray, oil_look_only: bool) -> np.ndarray:
  # permute oil/lookalike at scene level (parent_scene_id)
    by_scene: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if not oil_look_only or y[i] in (OIL, LOOKALIKE):
            by_scene[r["parent_scene_id"]].append(i)
    y2 = y.copy()
    scenes = list(by_scene.keys())
    if len(scenes) < 2:
        return y2
    scene_label = {}
    for pid in scenes:
        idx = by_scene[pid][0]
        scene_label[pid] = y[idx]
    oil_scenes = [p for p, lab in scene_label.items() if lab == OIL]
    look_scenes = [p for p, lab in scene_label.items() if lab == LOOKALIKE]
    if not oil_scenes or not look_scenes:
        return y2
    rng = np.random.RandomState(0)
    oil_scenes = list(oil_scenes)
    look_scenes = list(look_scenes)
    rng.shuffle(oil_scenes)
    rng.shuffle(look_scenes)
    n_swap = min(len(oil_scenes), len(look_scenes))
    for i in range(n_swap):
        a, b = oil_scenes[i], look_scenes[i]
        la, lb = scene_label[a], scene_label[b]
        for idx in by_scene[a]:
            y2[idx] = lb
        for idx in by_scene[b]:
            y2[idx] = la
    return y2


def _threshold_for_oil_recall(scene_ids, labels, scores, target_recall: float) -> float:
    """Lower threshold on P(oil) to reach target oil-scene recall (labels: 1=oil)."""
    oil_idx = [i for i, lab in enumerate(labels) if lab == 1]
    if not oil_idx:
        return float("nan")
    oil_sc = np.array([scores[i] for i in oil_idx])
    order = np.sort(oil_sc)[::-1]
    n_hit = max(1, int(math.ceil(target_recall * len(oil_idx))))
    if n_hit > len(order):
        return float(order[-1]) if len(order) else 0.0
    return float(order[n_hit - 1])


def false_alarm_at_oil_recall_cv(
    scenes_val: List[dict],
    rows_all: List[dict],
    groups: np.ndarray,
    clf_factory,
    X, y,
    seeds=(11, 22, 33),
    n_splits=5,
    targets=(0.90, 0.95),
):
    """OP from TRAIN-fold scenes; false-alarm on TEST-fold lookalike / no_oil scenes."""
    out: Dict[str, list] = defaultdict(list)
    for seed in seeds:
        for tr, te in grouped_index_folds(groups, n_splits, seed):
            clf = clf_factory()
            clf.fit(X[tr], y[tr])
            proba = clf.predict_proba(X)
            oil_sc = proba[:, OIL] if proba.shape[1] > OIL else proba[:, -1]
            tr_parents = set(groups[i] for i in tr)
            te_parents = set(groups[i] for i in te)
            tr_scenes = [s for s in scenes_val if s["parent_scene_id"] in tr_parents
                         and s["class"] in ("oil", "lookalike", "no_oil")]
            te_scenes = [s for s in scenes_val if s["parent_scene_id"] in te_parents
                         and s["class"] in ("oil", "lookalike", "no_oil")]
            tr_labels, tr_scores, tr_sids = [], [], []
            for s in tr_scenes:
                if s["class"] not in ("oil", "lookalike"):
                    continue
                sid = s["sample_id"]
                tr_sids.append(sid)
                tr_labels.append(1 if s["class"] == "oil" else 0)
                idx = [i for i, r in enumerate(rows_all) if r["sample_id"] == sid]
                tr_scores.append(float(max(oil_sc[i] for i in idx)) if idx else 0.0)
            for targ in targets:
                thr = _threshold_for_oil_recall(tr_sids, tr_labels, tr_scores, targ)
                if math.isnan(thr):
                    continue
                look_te = [s for s in te_scenes if s["class"] == "lookalike"]
                nooil_te = [s for s in te_scenes if s["class"] == "no_oil"]
                for tag, subset in (("lookalike", look_te), ("no_oil", nooil_te)):
                    if not subset:
                        continue
                    alarms = []
                    for s in subset:
                        idx = [i for i, r in enumerate(rows_all) if r["sample_id"] == s["sample_id"]]
                        sc = float(max(oil_sc[i] for i in idx)) if idx else 0.0
                        alarms.append(1.0 if sc >= thr else 0.0)
                    out["fa_%s_oil_recall_%.0f" % (tag, targ * 100)].append(float(np.mean(alarms)))
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} for k, v in out.items()}


def grouped_cv_full(
    X, y, groups, rows, clf_factory, scenes_val_ol: List[dict],
    scene_feats: Optional[np.ndarray] = None, scene_labels: Optional[np.ndarray] = None,
    seeds=(11, 22, 33), n_splits=5,
):
    out: Dict[str, Any] = defaultdict(list)
    ctx_idx = [i for i, k in enumerate(BLOB_FEATURE_NAMES) if k in CONTEXT_ONLY_FEATURES]
    X_ctx = X[:, ctx_idx] if ctx_idx else X
    for seed in seeds:
        for tr, te in grouped_index_folds(groups, n_splits, seed):
            clf = clf_factory()
            clf.fit(X[tr], y[tr])
            proba = clf.predict_proba(X[te])
            pred = proba.argmax(axis=1)
            out["macro_f1"].append(f1_score(y[te], pred, average="macro", zero_division=0))
            out["confusion"].append(confusion_matrix(y[te], pred, labels=[BACKGROUND, LOOKALIKE, OIL]).tolist())
            rows_te = [rows[i] for i in te]
            oil_sc = proba[:, OIL] if proba.shape[1] > OIL else proba[:, -1]
            test_parents = set(groups[i] for i in te)
            scenes_te = [s for s in scenes_val_ol if s["parent_scene_id"] in test_parents]
            out["scene_oil_vs_lookalike_auroc"].append(
                scene_oil_vs_lookalike_auroc(scenes_te, rows_te, oil_sc))
            for pos, neg, tag in [(OIL, LOOKALIKE, "oil_vs_lookalike"),
                                  (OIL, BACKGROUND, "oil_vs_background"),
                                  (LOOKALIKE, BACKGROUND, "lookalike_vs_background")]:
                m = np.isin(y[te], [pos, neg])
                if m.sum() < 5 or len(np.unique(y[te][m])) < 2:
                    continue
                yt = (y[te][m] == pos).astype(int)
                out[tag + "_auroc"].append(roc_auc_score(yt, proba[m, pos]))
                out[tag + "_ap"].append(average_precision_score(yt, proba[m, pos]))
            clf_c = clf_factory()
            clf_c.fit(X_ctx[tr], y[tr])
            proba_c = clf_c.predict_proba(X_ctx[te])
            m = np.isin(y[te], [OIL, LOOKALIKE])
            if m.sum() >= 5 and len(np.unique(y[te][m])) == 2:
                out["context_only_oil_vs_lookalike_auroc"].append(
                    roc_auc_score((y[te][m] == OIL).astype(int), proba_c[m, OIL]))
            y_perm_tr = shuffle_scene_labels([rows[i] for i in tr], y[tr], True)
            y_perm_te = shuffle_scene_labels(rows_te, y[te], True)
            clf_null = clf_factory()
            clf_null.fit(X[tr], y_perm_tr)
            pn = clf_null.predict_proba(X[te])
            m = np.isin(y_perm_te, [OIL, LOOKALIKE])
            if m.sum() >= 5 and len(np.unique(y_perm_te[m])) == 2:
                try:
                    out["perm_null_oil_vs_lookalike_auroc"].append(
                        roc_auc_score((y_perm_te[m] == OIL).astype(int), pn[m, OIL]))
                except ValueError:
                    out["perm_null_oil_vs_lookalike_auroc"].append(0.5)
            if te.size >= 40:
                try:
                    pi_idx = te
                    if te.size > 2000:
                        rng = np.random.RandomState(seed)
                        pi_idx = rng.choice(te, size=2000, replace=False)
                    pi = permutation_importance(
                        clf, X[pi_idx], y[pi_idx], n_repeats=3, random_state=seed, n_jobs=1)
                    out["perm_importance"].append(
                        {n: float(pi.importances_mean[i]) for i, n in enumerate(BLOB_FEATURE_NAMES)})
                except Exception:
                    pass
    summary = {}
    for k, v in out.items():
        if k == "confusion":
            summary[k] = {"last_fold": v[-1] if v else None, "folds": v}
        elif k == "perm_importance" and v:
            agg = defaultdict(float)
            for d in v:
                for n, val in d.items():
                    agg[n] += val
            n_f = float(len(v))
            ranked = sorted(((n, agg[n] / n_f) for n in BLOB_FEATURE_NAMES), key=lambda x: -x[1])
            summary[k] = {"top15": ranked[:15], "n_folds": len(v)}
        else:
            summary[k] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
    return summary


def shortcut_scene_stats_cv(scene_rows_val: List[dict]) -> Dict[str, float]:
    feats, labels, parents = [], [], []
    seen = set()
    for row in scene_rows_val:
        sid = row["sample_id"]
        if sid in seen:
            continue
        seen.add(sid)
        if row["class"] not in ("oil", "lookalike"):
            continue
        labels.append(1 if row["class"] == "oil" else 0)
        feats.append([float(row[c]) for c in SCENE_STATS_COLS])
        parents.append(row["parent_scene_id"])
    if len(set(labels)) < 2:
        return {"mean": float("nan"), "std": 0.0, "n": 0}
    X = np.array(feats)
    y = np.array(labels)
    groups = np.array(parents)
    scores = []
    for seed in (11, 22, 33):
        for tr, te in grouped_index_folds(groups, min(5, len(_unique_groups(groups))), seed):
            if len(np.unique(y[te])) < 2:
                continue
            sc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            sc.fit(X[tr], y[tr])
            scores.append(float(roc_auc_score(y[te], sc.decision_function(X[te]))))
    if not scores:
        return {"mean": float("nan"), "std": 0.0, "n": 0}
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "n": len(scores)}


def train_val_transfer(X, y, rows, clf_factory, scenes_val_ol: List[dict]):
    tr = np.array([r["split"] == "TRAIN" for r in rows])
    va = np.array([r["split"] == "VAL" for r in rows])
    if tr.sum() < 30 or va.sum() < 30:
        return {"train_to_val_scene_auroc": float("nan")}
    clf = clf_factory()
    clf.fit(X[tr], y[tr])
    proba = clf.predict_proba(X[va])
    oil_sc = proba[:, OIL] if proba.shape[1] > OIL else proba[:, -1]
    rows_va = [rows[i] for i in np.where(va)[0]]
    return {"train_to_val_scene_auroc": scene_oil_vs_lookalike_auroc(
        scenes_val_ol, rows_va, oil_sc)}


def verdict_for(run_metrics: dict, oil_rule: str = "strict") -> Tuple[str, str]:
    hgb = run_metrics.get("classifiers", {}).get(VERDICT_CLASSIFIER, {})
    if oil_rule != "strict" and ("lenient" in run_metrics.get("classifiers", {})):
        hgb = run_metrics["classifiers"].get("hgb_lenient", hgb)
    auroc = hgb.get("val_grouped_cv", {}).get("scene_oil_vs_lookalike_auroc", {}).get("mean", float("nan"))
    baseline = max(
        run_metrics.get("stage1_max_prob_auroc", float("nan")),
        run_metrics.get("stage1_largest_blob_auroc", float("nan")),
    )
    gain = auroc - baseline if not (math.isnan(auroc) or math.isnan(baseline)) else float("nan")
    shortcut = run_metrics.get("shortcut_scene_stats_cv", {}).get("mean", float("nan"))
    trainval = hgb.get("train_to_val", {}).get("train_to_val_scene_auroc", float("nan"))
    n_look = run_metrics.get("n_lookalike_blobs", 0)
    reasons = []
    if n_look < VERDICT_MIN_LOOKALIKE_BLOBS:
        reasons.append("n_lookalike_blobs<%d" % VERDICT_MIN_LOOKALIKE_BLOBS)
    if not math.isnan(shortcut) and shortcut >= VERDICT_NOGO_SHORTCUT:
        reasons.append("shortcut_auroc>=%.2f" % VERDICT_NOGO_SHORTCUT)
    if not math.isnan(auroc) and auroc < VERDICT_NOGO_AUROC:
        reasons.append("auroc<%.2f" % VERDICT_NOGO_AUROC)
    if reasons:
        label = "NO-GO"
    elif (not math.isnan(auroc) and auroc >= VERDICT_GO_AUROC
          and not math.isnan(gain) and gain >= VERDICT_GO_GAIN
          and not math.isnan(shortcut) and shortcut <= VERDICT_GO_SHORTCUT_MAX
          and not math.isnan(trainval) and trainval >= VERDICT_GO_TRAINVAL_MIN):
        label = "GO"
    elif (not math.isnan(auroc) and auroc >= VERDICT_MARGINAL_AUROC_LO
          and not math.isnan(gain) and gain >= VERDICT_MARGINAL_GAIN_LO):
        label = "MARGINAL"
    else:
        label = "MARGINAL"
    detail = ("auroc=%.4f baseline_best=%.4f gain=%.4f shortcut_7a=%.4f train_val=%.4f n_look=%d"
              % (auroc, baseline, gain, shortcut, trainval, n_look))
    return label, detail + ("; " + "; ".join(reasons) if reasons else "")


def aggregate_top_misclassifications(
    rows: List[dict], y: np.ndarray, proba: np.ndarray, n_each: int = 20,
) -> Dict[str, List[dict]]:
    """Most confident wrong oil / lookalike blob predictions."""
    out: Dict[str, List[dict]] = {"lookalike_as_oil": [], "oil_as_lookalike": []}
    wrong_la = []
    wrong_oil = []
    pred = proba.argmax(axis=1)
    for r, yi, pj, pr in zip(rows, y, proba, pred):
        if yi == LOOKALIKE and pr == OIL:
            wrong_la.append((float(pj[OIL]), r))
        elif yi == OIL and pr == LOOKALIKE:
            wrong_oil.append((float(pj[LOOKALIKE]), r))
    wrong_la.sort(key=lambda x: -x[0])
    wrong_oil.sort(key=lambda x: -x[0])
    for sc, r in wrong_la[:n_each]:
        out["lookalike_as_oil"].append({
            "sample_id": r["sample_id"], "blob_id": r["blob_id"],
            "p_oil": sc, "class": r["class"],
        })
    for sc, r in wrong_oil[:n_each]:
        out["oil_as_lookalike"].append({
            "sample_id": r["sample_id"], "blob_id": r["blob_id"],
            "p_lookalike": sc, "class": r["class"],
        })
    return out


def plot_feature_histograms(X, y, out_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = list(BLOB_FEATURE_NAMES[:8])
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, feat in zip(axes.ravel(), top):
        idx = BLOB_FEATURE_NAMES.index(feat)
        for lab, name, c in [(OIL, "oil", "C0"), (LOOKALIKE, "look", "C1"), (BACKGROUND, "bg", "C2")]:
            m = y == lab
            if not m.any():
                continue
            ax.hist(X[m, idx], bins=30, alpha=0.45, label=name, color=c)
        ax.set_title(feat, fontsize=8)
        ax.legend(fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_contact_sheet(
    picks: List[dict], manifest_by_id: dict, out_path: Path, title: str, crop_px: int = 128,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not picks:
        return
    n = len(picks)
    ncol = 4
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2, nrow * 2))
    axes = np.atleast_2d(axes)
    for ax, blob in zip(axes.ravel(), picks):
        row = manifest_by_id.get(blob["sample_id"])
        if row is None:
            ax.axis("off")
            continue
        img, _ = _load_pair(row)
        if img is None:
            ax.axis("off")
            continue
        y0, x0 = int(blob.get("y0", 0)), int(blob.get("x0", 0))
        area = int(float(blob.get("area", 64)))
        side = max(crop_px, int(math.sqrt(area) * 2))
        cy, cx = y0 + side // 4, x0 + side // 4
        y1, y2 = max(0, cy - crop_px // 2), min(img.shape[0], cy + crop_px // 2)
        x1, x2 = max(0, cx - crop_px // 2), min(img.shape[1], cx + crop_px // 2)
        vv = img[y1:y2, x1:x2, 0]
        ax.imshow(vv, cmap="gray", vmin=-25, vmax=0)
        ax.set_title("%s b%s" % (blob["sample_id"][:12], blob["blob_id"]), fontsize=6)
        ax.axis("off")
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def pick_blob_contact_samples(blob_rows: List[dict], seed: int, per_class: int = 16) -> Dict[str, List[dict]]:
    rng = random.Random(seed)
    by_c: Dict[str, List[dict]] = defaultdict(list)
    for r in blob_rows:
        lab = int(r["label"])
        key = {OIL: "oil", LOOKALIKE: "lookalike", BACKGROUND: "background"}.get(lab)
        if key:
            by_c[key].append(r)
    out = {}
    for k, pool in by_c.items():
        pool = sorted(pool, key=lambda x: (x["sample_id"], x["blob_id"]))
        rng.shuffle(pool)
        out[k] = pool[:per_class]
    return out


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)
        if h:
            k.CloseHandle(h)
            return True
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_run_lock(out_dir: Path) -> Path:
    lock = out_dir / ".blob_feas.lock"
    if lock.exists():
        try:
            old = int(lock.read_text(encoding="utf-8").strip())
        except ValueError:
            old = -1
        if _process_alive(old):
            raise SystemExit("Another blob_feasibility run is active (pid %d)" % old)
        lock.unlink(missing_ok=True)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return lock


def plot_roc_curves(y, proba, out_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    for pos, neg, name in [(OIL, LOOKALIKE, "oil vs lookalike"),
                           (OIL, BACKGROUND, "oil vs background"),
                           (LOOKALIKE, BACKGROUND, "look vs bg")]:
        m = np.isin(y, [pos, neg])
        if m.sum() < 5 or len(np.unique(y[m])) < 2:
            continue
        yt = (y[m] == pos).astype(int)
        sc = proba[m, pos]
        prec, rec, _ = precision_recall_curve(yt, sc)
        fpr, tpr, _ = roc_curve_from_scores(yt, sc)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def roc_curve_from_scores(y_true, scores):
    order = np.argsort(-scores)
    y = y_true[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = tps / max(tps[-1] if len(tps) else 1, 1)
    fpr = fps / max(fps[-1] if len(fps) else 1, 1)
    return fpr, tpr, None


def read_blobs(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def xy_blobs(blob_rows: List[dict], run: str, thr: float, oil_min_overlap: float = OIL_OVERLAP_STRICT):
    rows = [r for r in blob_rows if r["run"] == run and float(r["threshold"]) == thr]
    kept = []
    for r in rows:
        if r["class"] == "oil":
            if float(r.get("oil_overlap_frac") or 0) < oil_min_overlap:
                continue
        kept.append(r)
    rows = kept
    if not rows:
        return None, None, None, None, None
    X = np.array([[float(r[k]) for k in BLOB_FEATURE_NAMES] for r in rows], dtype=np.float64)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    groups = np.array([r["parent_scene_id"] for r in rows])
    scenes = np.array([r["sample_id"] for r in rows])
    classes = np.array([r["class"] for r in rows])
    return X, y, groups, scenes, rows


def pairwise_metrics(y_true, y_score, pos, neg):
    mask = np.isin(y_true, [pos, neg])
    yt, ys = y_true[mask], y_score[mask]
    yt_bin = (yt == pos).astype(np.int64)
    if len(np.unique(yt_bin)) < 2:
        return {"auroc": float("nan"), "ap": float("nan")}
  # y_score should be P(pos)
    return {
        "auroc": float(roc_auc_score(yt_bin, ys)),
        "ap": float(average_precision_score(yt_bin, ys)),
    }


def grouped_cv_scores(X, y, groups, clf_factory, seeds=(0, 1, 2), n_splits=5):
    metrics = defaultdict(list)
    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        for tr, te in gkf.split(X, y, groups):
            rng = np.random.RandomState(seed)
            order = rng.permutation(len(tr))
            clf = clf_factory()
            clf.fit(X[tr[order]], y[tr[order]])
            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(X[te])
            else:
                proba = clf.decision_function(X[te])
                proba = np.stack([1 - proba, proba], axis=1) if proba.ndim == 1 else proba
            pred = proba.argmax(axis=1)
            for pos, neg, name in [(OIL, LOOKALIKE, "oil_vs_lookalike"),
                                   (OIL, BACKGROUND, "oil_vs_background"),
                                   (LOOKALIKE, BACKGROUND, "lookalike_vs_background")]:
                mask = np.isin(y[te], [pos, neg])
                if mask.sum() < 5 or len(np.unique(y[te][mask])) < 2:
                    continue
                yt_bin = (y[te][mask] == pos).astype(int)
                score = proba[te][mask, pos] if proba.shape[1] > pos else proba[te][mask, -1]
                metrics[name + "_auroc"].append(roc_auc_score(yt_bin, score))
                metrics[name + "_ap"].append(average_precision_score(yt_bin, score))
            metrics["macro_f1"].append(f1_score(y[te], pred, average="macro", zero_division=0))
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} for k, v in metrics.items()}


def scene_auroc_from_blobs(rows, proba_oil: np.ndarray):
    """One score per scene = max P(oil) over blobs."""
    by_scene = defaultdict(list)
    for r, p in zip(rows, proba_oil):
        by_scene[r["sample_id"]].append(p)
    scene_scores, scene_y = [], []
    klass_map = {}
    for r in rows:
        klass_map[r["sample_id"]] = r["class"]
    for sid, ps in by_scene.items():
        scene_scores.append(max(ps) if ps else 0.0)
        k = klass_map[sid]
        if k == "oil":
            scene_y.append(1)
        elif k in ("lookalike", "no_oil"):
            scene_y.append(0)
        else:
            scene_y.append(0)
    if len(np.unique(scene_y)) < 2:
        return float("nan")
    return float(roc_auc_score(scene_y, scene_scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low-threshold", type=float, default=0.30)
    ap.add_argument("--data-root", default=os.environ.get("MARINEX_DATA_ROOT", ""))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--launch-detached", action="store_true",
                    help="re-spawn self detached (Windows) and exit")
    ap.add_argument("--repair-csvs", action="store_true",
                    help="dedupe scenes/blobs and rewrite canonical headers (no extract)")
    args = ap.parse_args()

    if args.launch_detached:
        import subprocess
        env = os.environ.copy()
        cmd = [sys.executable, "-u", str(Path(__file__).resolve())]
        for a in sys.argv[1:]:
            if a != "--launch-detached":
                cmd.append(a)
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0x00000008)
        subprocess.Popen(cmd, env=env, creationflags=flags, close_fds=False,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("detached pid launched:", cmd, flush=True)
        return

    if args.data_root:
        os.environ["MARINEX_DATA_ROOT"] = args.data_root
    out_dir = Path(args.out_dir) if args.out_dir else storage.data_root() / "_blob_feas"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.repair_csvs:
        lock = out_dir / ".blob_feas.lock"
        if lock.exists() and _process_alive(int(lock.read_text(encoding="utf-8").strip() or -1)):
            raise SystemExit("Stop the active extract before --repair-csvs")
        print(json.dumps(repair_csv_integrity(out_dir), indent=2), flush=True)
        return
    run_lock = acquire_run_lock(out_dir)
    sys.stdout = _Tee(out_dir / "run.log")  # noqa: B003
    report_path = ROOT / ("reports/blob_feasibility_%s.md" % args.date)

    def _release_lock():
        run_lock.unlink(missing_ok=True)

    timings = {}
    manifest = ROOT / "data/manifests/REAL_S1_V1.csv"
    split_path = ROOT / "data/splits/real_s1_v1_split.json"
    split_map = stable_tile_meta([], split_path)
    all_rows = available_rows(manifest)
    rows = [r for r in all_rows if split_map.get(r.sample_id) in ("TRAIN", "VAL")]
    for r in rows:
        assert_split_allowed(split_map, r.sample_id)
    val_rows = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    train_pick = train_subsample(rows, split_map, TRAIN_PER_CLASS, BLOB_SEED)
    scenes = val_rows + train_pick
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    runs_loaded: List[Tuple[str, float, nn.Module, int]] = []
    sanity: Dict[str, Any] = {}
    sanity_path = out_dir / "sanity.json"
    run_refs: Dict[str, dict] = {}
    for run_id in RUNS:
        model, cfg, sel_thr, tile, _ = load_run(run_id)
        mj = json.loads((ROOT / "experiments/real_s1" / run_id / "metrics.json").read_text(encoding="utf-8"))
        best = mj["best"]
        if run_id == "full_20261105_slow_seed42":
            ref = best.get("global", best)
        else:
            ref = best.get("at_report_threshold", {}).get("global", best.get("global", best))
            if "dice" not in ref and "report_threshold" in best:
                sel_thr = float(best["report_threshold"])
                ref = best.get("at_report_threshold", {}).get("global", ref)
        run_refs[run_id] = ref
        runs_loaded.append((run_id, sel_thr, model, tile))

    if not args.skip_extract:
        t0 = time.perf_counter()
        extract_phase(out_dir, scenes, runs_loaded, split_map, args.low_threshold, device)
        timings["extract_s"] = time.perf_counter() - t0
        scene_rows = read_scenes(out_dir / "scenes.csv")
        for run_id, sel_thr, _, _ in runs_loaded:
            cfg = yaml.safe_load(
                (ROOT / "experiments/real_s1" / run_id / "config.yaml").read_text(encoding="utf-8"))
            rows_s = [r for r in scene_rows
                      if r["run"] == run_id and float(r["threshold"]) == sel_thr and r["split"] == "VAL"]
            if run_id == "full_20261105_slow_seed42":
                vids = set(cfg.get("val_sample_ids") or [])
                rows_s = [r for r in rows_s if r["sample_id"] in vids]
            sanity[run_id] = sanity_from_scene_rows(rows_s, run_refs[run_id], sel_thr)
            print("sanity folded", run_id, json.dumps(sanity[run_id]), flush=True)
            if not sanity[run_id].get("ok"):
                print("SANITY FAIL — purge outputs for", run_id, flush=True)
                # drop run rows from CSVs
                for path, filt in ((out_dir / "scenes.csv", lambda r: r["run"] != run_id),
                                   (out_dir / "blobs.csv", lambda r: r["run"] != run_id)):
                    if not path.exists():
                        continue
                    rows_csv = [r for r in csv.DictReader(path.open(encoding="utf-8")) if filt(r)]
                    if rows_csv:
                        with path.open("w", encoding="utf-8", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=rows_csv[0].keys())
                            w.writeheader()
                            w.writerows(rows_csv)
                _release_lock()
                raise SystemExit(1)
        sanity_path.write_text(json.dumps(sanity, indent=2), encoding="utf-8")

    blob_path = out_dir / "blobs.csv"
    if not blob_path.exists():
        _release_lock()
        raise SystemExit("missing blobs.csv; run extract first")
    if args.skip_extract:
        repair_csv_integrity(out_dir)
        if sanity_path.exists():
            sanity.update(json.loads(sanity_path.read_text(encoding="utf-8")))

    scene_path = out_dir / "scenes.csv"
    scene_rows = read_scenes(scene_path)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    eval_out: Dict[str, Any] = {}
    verdicts: Dict[str, Any] = {}
    t0 = time.perf_counter()
    blob_rows = read_blobs(blob_path)
    manifest_by_id = {r.sample_id: r for r in all_rows}

    def eval_block(run_id, thr, oil_min_overlap: float, tag: str):
        print("eval_block", run_id, thr, tag, oil_min_overlap, flush=True)
        pack = xy_blobs(blob_rows, run_id, thr, oil_min_overlap=oil_min_overlap)
        scenes_thr = [r for r in scene_rows if r["run"] == run_id and float(r["threshold"]) == thr]
        scenes_val = [r for r in scenes_thr if r["split"] == "VAL"]
        scenes_val_ol = [r for r in scenes_val if r["class"] in ("oil", "lookalike")]
        if pack[0] is None:
            return {"error": "no blobs", "oil_label_rule": tag}
        X, y, groups, _scenes_id, brow = pack
        n_look = int((y == LOOKALIKE).sum())
        val_m = np.array([r["split"] == "VAL" for r in brow])
        st1 = stage1_auroc_all_val(scenes_val_ol, "lookalike")
        block: Dict[str, Any] = {
            "oil_label_rule": tag,
            "oil_min_overlap": oil_min_overlap,
            "blob_counts": {"background": int((y == BACKGROUND).sum()),
                            "lookalike": n_look, "oil": int((y == OIL).sum())},
            "n_lookalike_blobs": n_look,
            "stage1_oil_vs_lookalike": st1,
            "stage1_max_prob_auroc": st1["max_prob_auroc"],
            "stage1_largest_blob_auroc": st1["largest_blob_auroc"],
            "stage1_oil_vs_no_oil": stage1_auroc_all_val(
                [r for r in scenes_val if r["class"] in ("oil", "no_oil")], "no_oil"),
            "shortcut_scene_stats_cv": shortcut_scene_stats_cv(scenes_val_ol),
            "train_flagged_rates": scene_flagged_rate(scenes_thr, "TRAIN"),
            "val_flagged_rates": scene_flagged_rate(scenes_thr, "VAL"),
            "classifiers": {},
        }
        for name, factory in (("hgb", clf_factory_hgb), ("logreg", clf_factory_lr)):
            clf_tag = name if tag == "strict" else "%s_%s" % (name, tag)
            rows_val = [brow[i] for i in np.where(val_m)[0]]
            cv = grouped_cv_full(
                X[val_m], y[val_m], groups[val_m], rows_val, factory, scenes_val_ol)
            ttv = train_val_transfer(X, y, brow, factory, scenes_val_ol)
            rows_val_fa = [brow[i] for i in np.where(val_m)[0]]
            fa = false_alarm_at_oil_recall_cv(
                scenes_val, rows_val_fa, groups[val_m], factory, X[val_m], y[val_m])
            clf_full = factory()
            clf_full.fit(X[val_m], y[val_m])
            proba_v = clf_full.predict_proba(X[val_m])
            pred_v = proba_v.argmax(axis=1)
            per_class = {}
            for lab, lname in [(OIL, "oil"), (LOOKALIKE, "lookalike"), (BACKGROUND, "background")]:
                mtrue = y[val_m] == lab
                mpred = pred_v == lab
                if not mtrue.any():
                    per_class[lname] = {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
                    continue
                prec = float((mtrue & mpred).sum() / max(mpred.sum(), 1))
                rec = float((mtrue & mpred).sum() / max(mtrue.sum(), 1))
                f1 = float(2 * prec * rec / max(prec + rec, 1e-9))
                per_class[lname] = {"precision": prec, "recall": rec, "f1": f1}
            block["classifiers"][clf_tag] = {
                "val_grouped_cv": cv,
                "train_to_val": ttv,
                "false_alarm_at_oil_recall": fa,
                "blob_per_class_prf": per_class,
            }
            if name == VERDICT_CLASSIFIER and not args.skip_plots and val_m.sum() > 50:
                plot_roc_curves(y[val_m], proba_v,
                                fig_dir / ("%s_thr%s_%s_%s_roc.png" % (run_id, thr, name, tag)),
                                "%s thr=%s %s %s" % (run_id, thr, name, tag))
                plot_feature_histograms(
                    X[val_m], y[val_m],
                    fig_dir / ("%s_thr%s_%s_%s_hist.png" % (run_id, thr, name, tag)),
                    "%s thr=%s %s" % (run_id, thr, name))
                rows_v = [brow[i] for i in np.where(val_m)[0]]
                block.setdefault("inspection", {})[clf_tag] = {
                    "top_misclassifications": aggregate_top_misclassifications(
                        rows_v, y[val_m], proba_v),
                }
                picks = pick_blob_contact_samples(rows_v, BLOB_SEED)
                for klass, plist in picks.items():
                    render_contact_sheet(
                        plist, manifest_by_id,
                        fig_dir / ("%s_thr%s_%s_%s_contact_%s.png" % (run_id, thr, name, tag, klass)),
                        "%s %s %s" % (run_id, klass, tag))
        return block

    print("eval_start blob_rows=%d scene_rows=%d" % (len(blob_rows), len(scene_rows)), flush=True)
    for run_id, sel_thr, _, _ in runs_loaded:
        eval_out[run_id] = {}
        for thr in (sel_thr, args.low_threshold):
            key = str(thr)
            block = eval_block(run_id, thr, OIL_OVERLAP_STRICT, "strict")
            block["oil_overlap_sensitivity"] = eval_block(run_id, thr, OIL_OVERLAP_LENIENT, "lenient")
            eval_out[run_id][key] = block
            vlabel, vdetail = verdict_for(block, "strict")
            verdicts["%s@%s" % (run_id, key)] = {"verdict": vlabel, "detail": vdetail}
    timings["eval_s"] = time.perf_counter() - t0

    payload = {"sanity": sanity, "eval": eval_out, "verdicts": verdicts, "timings": timings}
    (out_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Blob feasibility — %s" % args.date,
        "",
        "## 1. Sanity gate (folded into VAL extract @ selected thr)",
        "```json",
        json.dumps(sanity, indent=2),
        "```",
        "",
        "## 4–5. Eval highlights (see eval_summary.json for full folds)",
    ]
    for run_id, per_thr in eval_out.items():
        for thr_key, block in per_thr.items():
            if "error" in block:
                continue
            hgb = block.get("classifiers", {}).get("hgb", {})
            cv = hgb.get("val_grouped_cv", {})
            lines.append("### %s @ thr=%s" % (run_id, thr_key))
            lines.append("- stage-1 baselines (oil vs look): max_prob AUROC=%.4f largest_blob=%.4f"
                         % (block.get("stage1_max_prob_auroc", float("nan")),
                            block.get("stage1_largest_blob_auroc", float("nan"))))
            so = cv.get("scene_oil_vs_lookalike_auroc", {})
            lines.append("- HGB scene oil vs look AUROC: %.4f ± %.4f (n=%s)"
                         % (so.get("mean", float("nan")), so.get("std", 0), so.get("n", 0)))
            conf = cv.get("confusion", {}).get("last_fold")
            if conf:
                lines.append("- confusion (last VAL fold): `%s`" % conf)
            pi = cv.get("perm_importance", {}).get("top15")
            if pi:
                lines.append("- permutation importance top-15: `%s`" % pi[:5])
            fa = hgb.get("false_alarm_at_oil_recall", {})
            if fa:
                lines.append("- false-alarm @90/95%% oil recall: `%s`" % fa)
            insp = block.get("inspection", {}).get("hgb", {})
            if insp.get("top_misclassifications"):
                lines.append("- top misclassifications (HGB): `%s`" % json.dumps(insp, indent=2)[:2000])
            vkey = "%s@%s" % (run_id, thr_key)
            if vkey in verdicts:
                lines.append("- verdict: **%s** — %s" % (verdicts[vkey]["verdict"], verdicts[vkey]["detail"]))
            sens = block.get("oil_overlap_sensitivity", {})
            if sens and "classifiers" in sens:
                so2 = sens["classifiers"].get("hgb", {}).get("val_grouped_cv", {}).get(
                    "scene_oil_vs_lookalike_auroc", {})
                lines.append("- lenient oil overlap (10%%): scene AUROC %.4f" % so2.get("mean", float("nan")))
    lines.extend([
        "",
        "## 6. Verdicts (all)",
        "```json",
        json.dumps(verdicts, indent=2),
        "```",
        "",
        "## Timings (s)",
        json.dumps(timings, indent=2),
        "",
        "## Full metrics JSON",
        "`%s`" % (out_dir / "eval_summary.json"),
        "",
        "## Paths",
        "- scenes: `%s`" % scene_path,
        "- blobs: `%s`" % blob_path,
        "- figures: `%s`" % fig_dir,
        "",
        "## Label provenance",
        "Look-alike / no-oil: scene-inherited. Oil: strict ≥50%% GT overlap (eval); lenient ≥10%% reported.",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    _release_lock()


if __name__ == "__main__":
    main()