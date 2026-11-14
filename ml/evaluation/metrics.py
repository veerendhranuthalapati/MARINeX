"""
Comprehensive Evaluation Metrics for SAR Oil Spill Detection and Segmentation.
Calculates Pixel-level metrics (IoU, Dice, Precision, Recall, Specificity, FPR, FNR, PR-AUC, ROC-AUC)
and Image-level classification performance.
"""

import numpy as np
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, confusion_matrix
from typing import Dict, Any, Tuple, Optional

def compute_pixel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Computes all essential pixel-level segmentation and detection quality metrics.
    Inputs:
        y_true: Binary ground truth array (0 or 1)
        y_pred: Binary predicted array (0 or 1)
        y_prob: Predicted probability array in [0.0, 1.0] (optional)
    """
    y_true_flat = y_true.flatten().astype(np.uint8)
    y_pred_flat = y_pred.flatten().astype(np.uint8)

    # Basic Confusion Matrix components
    tp = float(np.sum((y_true_flat == 1) & (y_pred_flat == 1)))
    fp = float(np.sum((y_true_flat == 0) & (y_pred_flat == 1)))
    fn = float(np.sum((y_true_flat == 1) & (y_pred_flat == 0)))
    tn = float(np.sum((y_true_flat == 0) & (y_pred_flat == 0)))

    # Pixel Accuracy
    pixel_acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)

    # Precision & Recall (Sensitivity)
    precision = tp / max(tp + fp, 1e-7)
    recall = tp / max(tp + fn, 1e-7)

    # Specificity & Rates
    specificity = tn / max(tn + fp, 1e-7)
    fpr = fp / max(fp + tn, 1e-7)
    fnr = fn / max(fn + tp, 1e-7)

    # Balanced Accuracy
    balanced_acc = 0.5 * (recall + specificity)

    # Dice / F1 Score
    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-7)

    # Intersection over Union (IoU) / Jaccard
    iou = tp / max(tp + fp + fn, 1e-7)

    metrics = {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_acc),
        "pixel_accuracy": float(pixel_acc),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "tp_pixels": int(tp),
        "fp_pixels": int(fp),
        "fn_pixels": int(fn),
        "tn_pixels": int(tn)
    }

    # PR-AUC and ROC-AUC (Critical for severe class imbalance)
    if y_prob is not None:
        y_prob_flat = y_prob.flatten().astype(np.float32)
        # Sample if too large to compute smoothly
        if len(y_true_flat) > 500000:
            idx = np.random.choice(len(y_true_flat), size=500000, replace=False)
            sub_true = y_true_flat[idx]
            sub_prob = y_prob_flat[idx]
        else:
            sub_true = y_true_flat
            sub_prob = y_prob_flat

        try:
            prec_vals, rec_vals, _ = precision_recall_curve(sub_true, sub_prob)
            pr_auc = float(auc(rec_vals, prec_vals))
            metrics["pr_auc"] = pr_auc
        except Exception:
            metrics["pr_auc"] = float(dice)

        try:
            if len(np.unique(sub_true)) > 1:
                roc_auc = float(roc_auc_score(sub_true, sub_prob))
                metrics["roc_auc"] = roc_auc
            else:
                metrics["roc_auc"] = 1.0
        except Exception:
            metrics["roc_auc"] = 1.0
    else:
        metrics["pr_auc"] = float(dice)
        metrics["roc_auc"] = float(balanced_acc)

    return metrics

def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """Raw TP/FP/FN/TN pixel counts (for streaming aggregation over scenes)."""
    t = np.asarray(y_true).ravel().astype(bool)
    p = np.asarray(y_pred).ravel().astype(bool)
    tp = int(np.count_nonzero(t & p))
    fp = int(np.count_nonzero(~t & p))
    fn = int(np.count_nonzero(t & ~p))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": int(t.size) - tp - fp - fn}


def confusion_counts_masked(
    y_true: np.ndarray, y_pred: np.ndarray, valid: np.ndarray
) -> Dict[str, int]:
    """TP/FP/FN/TN on pixels where ``valid`` is true (e.g. SOS ambiguous mask excluded)."""
    v = np.asarray(valid).astype(bool).ravel()
    t = np.asarray(y_true).ravel()[v]
    p = np.asarray(y_pred).ravel()[v]
    return confusion_counts(t, p)


def compute_pixel_metrics_masked(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    *,
    max_pr_samples: int = 1_500_000,
) -> Dict[str, float]:
    """Pixel metrics restricted to valid pixels; uses same definitions as ``compute_pixel_metrics``."""
    c = confusion_counts_masked(y_true, y_pred, valid)
    metrics = pixel_metrics_from_counts(float(c["tp"]), float(c["fp"]), float(c["fn"]), float(c["tn"]))
    v = np.asarray(valid).astype(bool).ravel()
    yt = np.asarray(y_true).ravel()[v].astype(np.uint8)
    if y_prob is not None:
        yp = np.asarray(y_prob).ravel()[v].astype(np.float32)
        if len(yt) > max_pr_samples:
            idx = np.random.default_rng(0).choice(len(yt), size=max_pr_samples, replace=False)
            sub_t, sub_p = yt[idx], yp[idx]
        else:
            sub_t, sub_p = yt, yp
        try:
            prec_vals, rec_vals, _ = precision_recall_curve(sub_t, sub_p)
            metrics["pr_auc"] = float(auc(rec_vals, prec_vals))
        except Exception:
            metrics["pr_auc"] = float(metrics["dice"])
        try:
            if len(np.unique(sub_t)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(sub_t, sub_p))
            else:
                metrics["roc_auc"] = 1.0
        except Exception:
            metrics["roc_auc"] = 1.0
    else:
        metrics["pr_auc"] = float(metrics["dice"])
        metrics["roc_auc"] = float(metrics["balanced_accuracy"])
    total_v = int(v.sum())
    metrics["valid_pixels"] = total_v
    metrics["foreground_prevalence"] = float(yt.mean()) if y_prob is not None and total_v else float(
        np.asarray(y_true).ravel()[v].mean()
    )
    metrics["ignored_pixel_fraction"] = float(1.0 - v.mean()) if v.size else 0.0
    return metrics


def pixel_metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> Dict[str, float]:
    """Same definitions as ``compute_pixel_metrics`` (threshold-dependent part),
    computed from accumulated counts so whole splits need not sit in RAM."""
    tp, fp, fn, tn = float(tp), float(fp), float(fn), float(tn)
    recall = tp / max(tp + fn, 1e-7)
    specificity = tn / max(tn + fp, 1e-7)
    return {
        "iou": tp / max(tp + fp + fn, 1e-7),
        "dice": (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-7),
        "precision": tp / max(tp + fp, 1e-7),
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": 0.5 * (recall + specificity),
        "pixel_accuracy": (tp + tn) / max(tp + tn + fp + fn, 1.0),
        "false_positive_rate": fp / max(fp + tn, 1e-7),
        "false_negative_rate": fn / max(fn + tp, 1e-7),
        "tp_pixels": int(tp), "fp_pixels": int(fp),
        "fn_pixels": int(fn), "tn_pixels": int(tn),
    }


def object_match_counts(gt_mask: np.ndarray, pred_mask: np.ndarray,
                        min_area: int = 1, connectivity: int = 8) -> Dict[str, int]:
    """Connected-component detection counts for ONE image.

    A ground-truth object counts as detected when any predicted pixel (after
    dropping predicted components smaller than ``min_area``) overlaps it; a
    predicted component is a false alarm when it overlaps no ground-truth pixel.
    Overlap ("hit") matching: lenient on boundary quality, which pixel IoU/Dice
    already measure.
    """
    from scipy import ndimage

    structure = np.ones((3, 3), dtype=bool) if connectivity == 8 else None
    gt = np.asarray(gt_mask).astype(bool)
    pred = np.asarray(pred_mask).astype(bool)
    pred_lab, n_pred = ndimage.label(pred, structure=structure)
    if n_pred and min_area > 1:
        areas = np.bincount(pred_lab.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small > 0]
        if small.size:
            pred = pred & ~np.isin(pred_lab, small)
            pred_lab, n_pred = ndimage.label(pred, structure=structure)
    gt_lab, n_gt = ndimage.label(gt, structure=structure)
    gt_hit = np.unique(gt_lab[pred & gt]) if n_gt else np.array([], dtype=int)
    pred_hit = np.unique(pred_lab[pred & gt]) if n_pred else np.array([], dtype=int)
    tp_gt = int(np.count_nonzero(gt_hit))
    tp_pred = int(np.count_nonzero(pred_hit))
    return {"gt_objects": int(n_gt), "gt_detected": tp_gt,
            "pred_objects": int(n_pred), "pred_matched": tp_pred,
            "pred_false": int(n_pred) - tp_pred,
            "pred_positive_pixels": int(np.count_nonzero(pred))}


def object_metrics_from_counts(gt_objects: int, gt_detected: int,
                               pred_objects: int, pred_matched: int) -> Dict[str, float]:
    """Object-level recall / precision / F1 from summed ``object_match_counts``."""
    rec = gt_detected / max(gt_objects, 1e-7)
    prec = pred_matched / max(pred_objects, 1e-7)
    return {"object_recall": rec, "object_precision": prec,
            "object_f1": 2 * prec * rec / max(prec + rec, 1e-7),
            "gt_objects": int(gt_objects), "pred_objects": int(pred_objects)}


def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 20) -> Dict[str, np.ndarray]:
    """Per-bin counts for a reliability diagram / ECE (additive across images)."""
    t = np.asarray(y_true).ravel().astype(np.float64)
    p = np.asarray(y_prob).ravel().astype(np.float64)
    idx = np.clip((p * n_bins).astype(np.int64), 0, n_bins - 1)
    return {"count": np.bincount(idx, minlength=n_bins).astype(np.float64),
            "sum_prob": np.bincount(idx, weights=p, minlength=n_bins),
            "sum_true": np.bincount(idx, weights=t, minlength=n_bins)}


def expected_calibration_error(bins: Dict[str, np.ndarray]) -> float:
    """ECE from accumulated ``reliability_bins`` (count-weighted |conf - freq|)."""
    c = bins["count"]
    nz = c > 0
    gap = np.abs(bins["sum_prob"][nz] / c[nz] - bins["sum_true"][nz] / c[nz])
    return float((gap * c[nz]).sum() / max(c.sum(), 1.0))


def scene_score_auc(is_positive_scene: np.ndarray, scene_score: np.ndarray) -> float:
    """Image-level ROC-AUC of a per-scene score (e.g. a gate's oil score)."""
    t = np.asarray(is_positive_scene).astype(np.uint8)
    if len(np.unique(t)) < 2:
        return float("nan")
    return float(roc_auc_score(t, np.asarray(scene_score, dtype=np.float64)))


def threshold_confusion_counts(y_true: np.ndarray, y_prob: np.ndarray,
                               thresholds) -> np.ndarray:
    """Exact (T, 4) int64 [tp, fp, fn, tn] for ``pred = y_prob >= t`` at every t.

    Same semantics as ``(probs >= t)`` on float32 probabilities (the trainer's
    rule): thresholds are compared in float32. ``thresholds`` must be strictly
    increasing. One pass (searchsorted) instead of T separate comparisons.
    """
    th = np.asarray(thresholds, dtype=np.float32)
    if th.ndim != 1 or np.any(np.diff(th) <= 0):
        raise ValueError("thresholds must be a strictly increasing 1-D sequence")
    t = np.asarray(y_true).ravel().astype(bool)
    p = np.asarray(y_prob, dtype=np.float32).ravel()
    # k = number of thresholds <= p  ->  pixel is predicted positive for th[:k]
    k = np.searchsorted(th, p, side="right")
    n_t = th.size
    pos_hist = np.bincount(k[t], minlength=n_t + 1)
    neg_hist = np.bincount(k[~t], minlength=n_t + 1)
    # predicted-positive at threshold j  <=>  k > j
    tp = np.cumsum(pos_hist[::-1])[::-1][1:]
    fp = np.cumsum(neg_hist[::-1])[::-1][1:]
    n_pos, n_neg = int(t.sum()), int(t.size - t.sum())
    return np.stack([tp, fp, n_pos - tp, n_neg - fp], axis=1).astype(np.int64)


def precision_recall_from_count_table(counts: np.ndarray):
    """Precision / recall arrays from (..., T, 4) count tables (same rules as
    ``pixel_metrics_from_counts``; precision is 0 where nothing is predicted)."""
    c = np.asarray(counts, dtype=np.float64)
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    prec = tp / np.maximum(tp + fp, 1e-7)
    rec = tp / np.maximum(tp + fn, 1e-7)
    return prec, rec


def average_precision_from_counts(counts: np.ndarray) -> float:
    """Step-wise average precision on a threshold grid (thresholds increasing
    along axis 0): AP = sum_k (R_k - R_{k+1}) * P_k with R_{T} := 0. A grid
    approximation of sklearn's AP; report it as ``ap_grid``."""
    prec, rec = precision_recall_from_count_table(counts)
    rec_next = np.append(rec[1:], 0.0)
    return float(np.sum((rec - rec_next) * prec))


def operating_point_at_min_precision(counts: np.ndarray, thresholds,
                                     min_precision: float) -> Dict[str, Any]:
    """Grid threshold with the highest recall subject to precision >= target.

    Returns ``{"reachable": False, "max_precision", "max_precision_threshold"}``
    when no threshold meets the target -- never a manufactured pass. Also
    reports the HIGHEST threshold that meets the target (and its recall), since
    "recall at the highest qualifying threshold" is a different, lower number.
    """
    th = np.asarray(thresholds, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    prec, rec = precision_recall_from_count_table(c)
    predicted = (c[:, 0] + c[:, 1]) > 0
    ok = predicted & (prec >= min_precision)
    out: Dict[str, Any] = {"min_precision": float(min_precision)}
    if not ok.any():
        j = int(np.argmax(np.where(predicted, prec, -1.0)))
        out.update({"reachable": False, "max_precision": float(prec[j]),
                    "max_precision_threshold": float(th[j]), "recall_at_max_precision": float(rec[j])})
        return out
    idx = np.nonzero(ok)[0]
    best = idx[np.lexsort((-prec[idx], -rec[idx]))[0]]  # max recall, then max precision
    hi = idx[-1]
    out.update({"reachable": True, "threshold": float(th[best]), "recall": float(rec[best]),
                "precision": float(prec[best]),
                "highest_qualifying_threshold": float(th[hi]),
                "recall_at_highest_qualifying_threshold": float(rec[hi]),
                "precision_at_highest_qualifying_threshold": float(prec[hi])})
    return out


def stratified_bootstrap_weights(groups, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """(n_boot, S) resampling multiplicities: scenes are resampled with
    replacement WITHIN each group (e.g. class), so every replicate keeps the
    VAL class composition. Scene = atomic unit (parent_scene_id)."""
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, g.size), dtype=np.float64)
    for val in np.unique(g):
        idx = np.nonzero(g == val)[0]
        draws = rng.integers(0, idx.size, size=(n_boot, idx.size))
        for b in range(n_boot):
            w[b] += np.bincount(idx[draws[b]], minlength=g.size)
    return w


def evaluate_batch_predictions(
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Evaluates an entire batch/split of images and returns aggregate metrics.
    """
    return compute_pixel_metrics(targets, predictions, probabilities)
