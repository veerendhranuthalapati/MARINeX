"""Thin/sparse slick error analysis and diagnostics (Cantarell val)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.evaluation.external.tiling import iter_tile_windows

TILE_SIZE = 256
OVERLAP = 64
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts, compute_pixel_metrics

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None


def object_recall_components(gt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Instance recall: fraction of GT components with any overlapping predicted FG."""
    if ndimage is None:
        return {"object_recall": float("nan"), "n_gt_objects": 0, "n_hit_objects": 0}
    gt = (gt > 0).astype(np.uint8)
    pred = (pred > 0).astype(np.uint8)
    labeled, n_gt = ndimage.label(gt)
    if n_gt == 0:
        return {"object_recall": 1.0, "n_gt_objects": 0, "n_hit_objects": 0}
    hits = 0
    for lab in range(1, n_gt + 1):
        comp = labeled == lab
        if (pred[comp] > 0).any():
            hits += 1
    return {
        "object_recall": float(hits / n_gt),
        "n_gt_objects": int(n_gt),
        "n_hit_objects": int(hits),
    }


def _largest_component_stats(gt: np.ndarray) -> Dict[str, float]:
    if ndimage is None or not gt.any():
        return {"largest_comp_area": 0.0, "aspect_ratio": 0.0}
    labeled, n = ndimage.label(gt)
    if n == 0:
        return {"largest_comp_area": 0.0, "aspect_ratio": 0.0}
    sizes = ndimage.sum(gt, labeled, range(1, n + 1))
    lab = int(np.argmax(sizes)) + 1
    ys, xs = np.where(labeled == lab)
    h = float(ys.max() - ys.min() + 1)
    w = float(xs.max() - xs.min() + 1)
    ar = max(h, w) / max(min(h, w), 1.0)
    return {"largest_comp_area": float(sizes.max()), "aspect_ratio": float(ar)}


def classify_slick_morphology(
    gt: np.ndarray,
    img: np.ndarray,
    prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    gt = (gt > 0).astype(np.uint8)
    pred = (prob >= threshold).astype(np.uint8)
    h, w = gt.shape
    fg_frac = float(gt.mean())
    comp = _largest_component_stats(gt)
    edge_band = 24
    edge_mask = np.zeros_like(gt)
    edge_mask[:edge_band, :] = 1
    edge_mask[-edge_band:, :] = 1
    edge_mask[:, :edge_band] = 1
    edge_mask[:, -edge_band:] = 1
    edge_frac = float((gt & edge_mask).sum() / max(gt.sum(), 1))

    # Tile seam grid (interior seams only)
    seam = np.zeros_like(gt)
    stride = TILE_SIZE - OVERLAP
    for y in range(stride, h - TILE_SIZE, stride):
        if 0 < y < h:
            seam[y : y + 2, :] = 1
    for x in range(stride, w - TILE_SIZE, stride):
        if 0 < x < w:
            seam[:, x : x + 2] = 1
    seam_frac = float((gt & seam).sum() / max(gt.sum(), 1))

    pix = pixel_metrics_from_counts(*[float(confusion_counts(gt, pred)[k]) for k in ("tp", "fp", "fn", "tn")])
    obj = object_recall_components(gt, pred)

    in_gt = gt.astype(bool)
    contrast = 0.0
    if in_gt.any():
        contrast = float(img[in_gt].mean() - img[~in_gt].mean())

    tags: List[str] = []
    if fg_frac < 0.005:
        tags.append("small_slick")
    if fg_frac < 0.02 and comp["aspect_ratio"] >= 4.0:
        tags.append("thin_elongated")
    if obj.get("n_gt_objects", 0) >= 2:
        tags.append("disconnected_multicomponent")
    if abs(contrast) < 8.0 and gt.sum() > 0:
        tags.append("low_contrast")
    if edge_frac >= 0.35:
        tags.append("near_image_boundary")
    if seam_frac >= 0.25:
        tags.append("crosses_tile_seam")
    if pix["recall"] < 0.5 and gt.sum() > 0:
        tags.append("low_pixel_recall")
    if pix["recall"] > 0.1 and pix["recall"] < 0.95 and gt.sum() > 100:
        tags.append("partial_detection")

    return {
        "gt_fg_fraction": fg_frac,
        "pred_fg_fraction": float(pred.mean()),
        "pixel_recall": pix["recall"],
        "pixel_precision": pix["precision"],
        "missed_fg_pixels": int(confusion_counts(gt, pred)["fn"]),
        "false_positive_pixels": int(confusion_counts(gt, pred)["fp"]),
        "contrast_dn_gt_minus_bg": contrast,
        "edge_touch_fraction": edge_frac,
        "tile_seam_touch_fraction": seam_frac,
        "largest_component_area_px": comp["largest_comp_area"],
        "largest_component_aspect_ratio": comp["aspect_ratio"],
        **obj,
        "tags": tags,
    }


def category_histogram(per_image: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for row in per_image:
        for tag in row.get("tags", []):
            counts[tag] = counts.get(tag, 0) + 1
    return {"tag_counts": counts, "n_images": len(per_image)}


def render_paired_v3_v31_panel(
    out_path: Path,
    img: np.ndarray,
    gt: np.ndarray,
    prob_v3: np.ndarray,
    prob_v31: np.ndarray,
    threshold: float,
    *,
    title: str = "",
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    gt_b = (gt > 0).astype(np.uint8)
    p3 = (prob_v3 >= threshold).astype(np.uint8)
    p31 = (prob_v31 >= threshold).astype(np.uint8)

    def _overlay(pred: np.ndarray) -> np.ndarray:
        fn = (gt_b > 0) & (pred == 0)
        fp = (gt_b == 0) & (pred > 0)
        ov = np.stack([img / 255.0] * 3, axis=-1)
        ov[..., 1] = np.clip(ov[..., 1] + fn.astype(np.float32) * 0.55, 0, 1)
        ov[..., 0] = np.clip(ov[..., 0] + fp.astype(np.float32) * 0.45, 0, 1)
        return ov

    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    ax[0, 0].imshow(img, cmap="gray")
    ax[0, 0].set_title("SAR")
    ax[0, 1].imshow(gt_b, cmap="gray")
    ax[0, 1].set_title("GT")
    ax[0, 2].imshow(prob_v3, cmap="magma", vmin=0, vmax=1)
    ax[0, 2].set_title("V3 prob")
    ax[0, 3].imshow(prob_v31, cmap="magma", vmin=0, vmax=1)
    ax[0, 3].set_title("V3.1 prob")
    ax[1, 0].imshow(p3, cmap="gray")
    ax[1, 0].set_title(f"V3 bin@{threshold:.2f}")
    ax[1, 1].imshow(p31, cmap="gray")
    ax[1, 1].set_title(f"V3.1 bin@{threshold:.2f}")
    ax[1, 2].imshow(_overlay(p3))
    ax[1, 2].set_title("V3 FP/FN")
    ax[1, 3].imshow(_overlay(p31))
    ax[1, 3].set_title("V3.1 FP/FN")
    if title:
        fig.suptitle(title)
    for a in ax.ravel():
        a.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def render_diagnostic_panel(
    out_path: Path,
    img: np.ndarray,
    gt: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    *,
    title: str = "",
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    gt = (gt > 0).astype(np.uint8)
    pred = (prob >= threshold).astype(np.uint8)
    fn = (gt > 0) & (pred == 0)
    fp = (gt == 0) & (pred > 0)
    overlay = np.stack([img / 255.0] * 3, axis=-1)
    overlay[..., 1] = np.clip(overlay[..., 1] + fn.astype(np.float32) * 0.55, 0, 1)
    overlay[..., 0] = np.clip(overlay[..., 0] + fp.astype(np.float32) * 0.45, 0, 1)
    fn_hi = np.zeros_like(img, dtype=np.float32)
    fn_hi[fn] = 1.0

    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    ax[0, 0].imshow(img, cmap="gray")
    ax[0, 0].set_title("SAR")
    ax[0, 1].imshow(gt, cmap="gray")
    ax[0, 1].set_title("GT")
    ax[0, 2].imshow(prob, cmap="magma", vmin=0, vmax=1)
    ax[0, 2].set_title("Prob")
    ax[1, 0].imshow(pred, cmap="gray")
    ax[1, 0].set_title(f"Bin@{threshold:.2f}")
    ax[1, 1].imshow(overlay)
    ax[1, 1].set_title("FP red / FN green")
    ax[1, 2].imshow(fn_hi, cmap="hot")
    ax[1, 2].set_title("FN highlight")
    if title:
        fig.suptitle(title)
    for a in ax.ravel():
        a.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def metrics_at_threshold(probs: List[np.ndarray], gts: List[np.ndarray], threshold: float) -> Dict[str, Any]:
    tp = fp = fn = tn = 0.0
    per_dice: List[float] = []
    for prob, gt in zip(probs, gts):
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
        tn += c["tn"]
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        per_dice.append(m["dice"])
    micro = pixel_metrics_from_counts(tp, fp, fn, tn)
    p_all = np.concatenate([p.ravel() for p in probs])
    t_all = np.concatenate([g.ravel() for g in gts])
    pr = compute_pixel_metrics(t_all, (p_all >= threshold).astype(np.uint8), y_prob=p_all)
    return {
        "threshold": threshold,
        **micro,
        "macro_dice": float(np.mean(per_dice)) if per_dice else 0.0,
        "pr_auc": pr.get("pr_auc"),
        "mean_pred_fg_fraction": float(np.mean([(p >= threshold).mean() for p in probs])),
        "mean_gt_fg_fraction": float(np.mean([g.mean() for g in gts])),
        "fp_pixels_total": int(fp),
        "fn_pixels_total": int(fn),
    }


def select_operating_profiles(sweep: List[Dict[str, Any]]) -> Dict[str, Any]:
    profiles: Dict[str, Any] = {}
    if not sweep:
        return profiles
    profiles["baseline_frozen"] = next((r for r in sweep if abs(r["threshold"] - 0.5) < 1e-9), sweep[0])
    feasible_prec90 = [r for r in sweep if r["precision"] >= 0.90]
    if feasible_prec90:
        profiles["high_precision_max_recall"] = max(feasible_prec90, key=lambda r: r["recall"])
    else:
        profiles["high_precision_max_recall"] = {"feasible": False, "note": "no threshold with val precision >= 0.90"}
    profiles["balanced_max_micro_dice"] = max(sweep, key=lambda r: r["dice"])
    feasible_prec80 = [r for r in sweep if r["precision"] >= 0.80]
    if feasible_prec80:
        profiles["high_sensitivity_max_recall"] = max(feasible_prec80, key=lambda r: r["recall"])
    else:
        profiles["high_sensitivity_max_recall"] = {"feasible": False, "note": "no threshold with val precision >= 0.80"}
    return profiles


def thin_line_stitch_audit() -> Dict[str, Any]:
    """Synthetic 1px horizontal line across tile seam — mean stitch should preserve."""
    h, w = 600, 800
    canvas = np.zeros((h, w), dtype=np.float32)
    y = 300
    canvas[y, 100:700] = 1.0
    from ml.evaluation.external.tiling import stitch_probability_tiles, extract_tile_padded, iter_tile_windows

    tiles = []
    for win in iter_tile_windows(h, w, TILE_SIZE, OVERLAP):
        patch = extract_tile_padded((canvas * 255).astype(np.uint8), win)
        # treat as perfect per-tile prob
        ph, pw = win.y1 - win.y0, win.x1 - win.x0
        prob = np.zeros((256, 256), dtype=np.float32)
        prob[:ph, :pw] = patch[:ph, :pw].astype(np.float32) / 255.0
        tiles.append((win, prob))
    back = stitch_probability_tiles(h, w, tiles)
    line_recall = float((back[y, 100:700] >= 0.5).mean())
    return {
        "synthetic_line_recall_after_stitch": line_recall,
        "max_abs_err_vs_input": float(np.max(np.abs(back - canvas))),
        "pass_line_visible": line_recall > 0.95,
    }
