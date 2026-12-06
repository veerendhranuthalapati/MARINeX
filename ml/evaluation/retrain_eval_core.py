"""REAL_S1 retrain eval — per-scene records and CPU-only aggregation (M1–M6)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from ml.evaluation.real_s1_val import THRESHOLDS as PIXEL_THRESHOLDS

EVAL_PROTOCOL_VERSION = "retrain_eval_reviewed_v3_2026-12-02"
OBJECT_COMPONENT_COUNTING_VERSION = "v2_overlap_scan_2026-12-03"
BLOB_MIN_AREA = 10
BOOT_SEED = 42
BOOT_N = 1000

PIXEL_GRID: Tuple[float, ...] = tuple(float(t) for t in PIXEL_THRESHOLDS)
THR_GRID: Tuple[float, ...] = PIXEL_GRID  # alias
OBJECT_SEARCH_GRID: Tuple[float, ...] = tuple(sorted(set(
    [round(0.05 + 0.05 * i, 2) for i in range(19)] + [0.91, 0.92, 0.99, 0.995, 0.999]
)))


def thr_id(thr: float) -> str:
    """Canonical threshold key; 0.995 and 0.999 must not collide with 0.99."""
    t = float(thr)
    for fmt in ("%.3f", "%.2f"):
        s = fmt % t
        if abs(float(s) - t) < 1e-9:
            return s.rstrip("0").rstrip(".") if "." in s else s
    return repr(t)


thr_key = thr_id  # backwards-compatible name


class SceneLoadError(RuntimeError):
    def __init__(self, sample_id: str, exc: BaseException):
        super().__init__("%s: %s" % (sample_id, exc))
        self.sample_id = sample_id
        self.exc = exc


def _blob_label_ids(labels: np.ndarray, stats: np.ndarray, min_area: int) -> List[int]:
    return [i for i in range(1, int(stats.shape[0])) if int(stats[i, cv2.CC_STAT_AREA]) >= min_area]


def extract_blobs(bin_mask: np.ndarray, min_area: int = BLOB_MIN_AREA) -> List[dict]:
    """Tiny masks only; for tests on small arrays."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bin_mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            out.append({
                "area": area,
                "centroid": (float(centroids[i][0]), float(centroids[i][1])),
                "mask": labels == i,
            })
    return out


def gt_component_label_ids(gt_u8: np.ndarray, min_area: int = BLOB_MIN_AREA) -> Tuple[int, np.ndarray, List[int]]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gt_u8, connectivity=8)
    ids = _blob_label_ids(labels, stats, min_area)
    return len(ids), labels, ids


def metrics_at_threshold(probs: np.ndarray, gt: np.ndarray, thr: float) -> dict:
    gt_pos = (gt > 0)
    pred = probs >= thr
    gt_n, gt_labels, gt_ids = gt_component_label_ids((gt > 0).astype(np.uint8))
    n, pred_labels, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    pred_ids = _blob_label_ids(pred_labels, stats, BLOB_MIN_AREA)
    zero_overlap = sum(1 for i in pred_ids if not (pred_labels == i)[gt_pos].any())
    hits = 0
    for gi in gt_ids:
        gpix = gt_labels == gi
        for pi in pred_ids:
            if (pred_labels == pi)[gpix].any():
                hits += 1
                break
    return {
        "pred_pixels": int(pred.sum()),
        "tp_pixels": int((pred & gt_pos).sum()),
        "pred_blobs_ge10": len(pred_ids),
        "zero_overlap_blobs": zero_overlap,
        "gt_components_ge10": gt_n,
        "gt_components_hit": hits,
    }


def _crop_roi(probs: np.ndarray, gt_pos: np.ndarray, gt_labels: np.ndarray, floor: float = 0.05):
    active = (probs >= floor) | gt_pos
    if not active.any():
        return probs, gt_pos, gt_labels, (0, probs.shape[0], 0, probs.shape[1])
    ys, xs = np.where(active)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return (
        probs[y0:y1, x0:x1],
        gt_pos[y0:y1, x0:x1],
        gt_labels[y0:y1, x0:x1],
        (y0, y1, x0, x1),
    )


def _overlap_blob_counts(
    pred_labels: np.ndarray,
    gt_pos: np.ndarray,
    gt_labels: np.ndarray,
    gt_ids: List[int],
    pred_ids: List[int],
) -> Tuple[int, int]:
    """Count zero-overlap predicted blobs and GT components with any pred overlap."""
    n_zero = 0
    for pi in pred_ids:
        if not np.any(gt_pos & (pred_labels == pi)):
            n_zero += 1
    n_hit = 0
    for gi in gt_ids:
        if np.any((pred_labels > 0) & (gt_labels == gi)):
            n_hit += 1
    return n_zero, n_hit


def metrics_at_threshold_cached_reference(
    probs: np.ndarray,
    gt_pos: np.ndarray,
    gt_labels: np.ndarray,
    gt_ids: List[int],
    gt_n: int,
    thr: float,
) -> dict:
    """Legacy nested-component scan (equivalence reference only)."""
    pred_full = probs >= thr
    pred_pixels = int(pred_full.sum())
    tp_pixels = int((pred_full & gt_pos).sum())
    n_pred, n_zero, n_hit = 0, 0, 0
    total_px = int(probs.size)
    if pred_pixels == 0:
        n_pred = n_zero = 0
        n_hit = 0
    elif pred_pixels == total_px:
        _, pred_labels, stats, _ = cv2.connectedComponentsWithStats(pred_full.astype(np.uint8), connectivity=8)
        pred_ids = _blob_label_ids(pred_labels, stats, BLOB_MIN_AREA)
        n_pred = len(pred_ids)
        n_zero = sum(1 for pi in pred_ids if not (pred_labels == pi)[gt_pos].any())
        for gi in gt_ids:
            gpix = gt_labels == gi
            for pi in pred_ids:
                if (pred_labels == pi)[gpix].any():
                    n_hit += 1
                    break
    else:
        roi_floor = float(thr) if thr > 0 else 0.0
        pred_crop, gt_crop, gt_l_crop, _roi = _crop_roi(probs, gt_pos, gt_labels, floor=roi_floor)
        pred = pred_crop >= thr
        gt_sub = gt_l_crop
        gt_ids_sub = [gi for gi in gt_ids if (gt_sub == gi).any()] if gt_ids else []
        _, pred_labels, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
        pred_ids = _blob_label_ids(pred_labels, stats, BLOB_MIN_AREA)
        n_pred = len(pred_ids)
        n_zero = sum(1 for pi in pred_ids if not (pred_labels == pi)[gt_crop].any())
        for gi in gt_ids_sub:
            gpix = gt_sub == gi
            for pi in pred_ids:
                if (pred_labels == pi)[gpix].any():
                    n_hit += 1
                    break
    return {
        "pred_pixels": pred_pixels,
        "tp_pixels": tp_pixels,
        "pred_blobs_ge10": n_pred,
        "zero_overlap_blobs": n_zero,
        "gt_components_ge10": gt_n,
        "gt_components_hit": n_hit,
    }


def metrics_at_threshold_cached(
    probs: np.ndarray,
    gt_pos: np.ndarray,
    gt_labels: np.ndarray,
    gt_ids: List[int],
    gt_n: int,
    thr: float,
) -> dict:
    pred_full = probs >= thr
    pred_pixels = int(pred_full.sum())
    tp_pixels = int((pred_full & gt_pos).sum())
    n_pred, n_zero, n_hit = 0, 0, 0
    total_px = int(probs.size)
    if pred_pixels == 0:
        n_pred = n_zero = 0
        n_hit = 0
    elif pred_pixels == total_px:
        _, pred_labels, stats, _ = cv2.connectedComponentsWithStats(pred_full.astype(np.uint8), connectivity=8)
        pred_ids = _blob_label_ids(pred_labels, stats, BLOB_MIN_AREA)
        n_pred = len(pred_ids)
        n_zero, n_hit = _overlap_blob_counts(pred_labels, gt_pos, gt_labels, gt_ids, pred_ids)
    else:
        roi_floor = float(thr) if thr > 0 else 0.0
        pred_crop, gt_crop, gt_l_crop, _roi = _crop_roi(probs, gt_pos, gt_labels, floor=roi_floor)
        pred = pred_crop >= thr
        gt_sub = gt_l_crop
        gt_ids_sub = [gi for gi in gt_ids if (gt_sub == gi).any()] if gt_ids else []
        _, pred_labels, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
        pred_ids = _blob_label_ids(pred_labels, stats, BLOB_MIN_AREA)
        n_pred = len(pred_ids)
        n_zero, n_hit = _overlap_blob_counts(pred_labels, gt_crop, gt_sub, gt_ids_sub, pred_ids)
    return {
        "pred_pixels": pred_pixels,
        "tp_pixels": tp_pixels,
        "pred_blobs_ge10": n_pred,
        "zero_overlap_blobs": n_zero,
        "gt_components_ge10": gt_n,
        "gt_components_hit": n_hit,
    }


def _object_block(computed: bool, blob: Optional[dict] = None, gt_n: int = 0) -> dict:
    if not computed:
        return {
            "computed": False,
            "pred_blobs_ge10": None,
            "zero_overlap_blobs": None,
            "gt_components_ge10": gt_n,
            "gt_components_hit": None,
        }
    assert blob is not None
    return {
        "computed": True,
        "pred_blobs_ge10": int(blob["pred_blobs_ge10"]),
        "zero_overlap_blobs": int(blob["zero_overlap_blobs"]),
        "gt_components_ge10": int(blob["gt_components_ge10"]),
        "gt_components_hit": int(blob["gt_components_hit"]),
    }


def scene_record(
    *,
    sample_id: str,
    parent_scene_id: str,
    klass: str,
    split: str,
    image_shape: Sequence[int],
    total_pixels: int,
    scene_seconds: float,
    probs: np.ndarray,
    mask: np.ndarray,
    thr_grid: Tuple[float, ...] = PIXEL_GRID,
    object_thr_grid: Tuple[float, ...] = OBJECT_SEARCH_GRID,
) -> dict:
    gt_pixels = int((mask > 0).sum())
    gt_pos = mask > 0
    gt_n, gt_labels, gt_ids = gt_component_label_ids((mask > 0).astype(np.uint8))
    localized_gt_eligible = gt_n > 0
    object_keys = {thr_id(t) for t in object_thr_grid}
    per_thr: Dict[str, dict] = {}
    for t in thr_grid:
        key = thr_id(t)
        pred = probs >= t
        per_thr[key] = {
            "pred_pixels": int(pred.sum()),
            "tp_pixels": int((pred & gt_pos).sum()),
            "object": _object_block(False, gt_n=gt_n),
        }
    for t in object_thr_grid:
        key = thr_id(t)
        if key not in per_thr:
            pred = probs >= t
            per_thr[key] = {
                "pred_pixels": int(pred.sum()),
                "tp_pixels": int((pred & gt_pos).sum()),
                "object": _object_block(False, gt_n=gt_n),
            }
        blob = metrics_at_threshold_cached(probs, gt_pos, gt_labels, gt_ids, gt_n, t)
        per_thr[key]["object"] = _object_block(True, blob=blob, gt_n=gt_n)
    return {
        "schema_version": EVAL_PROTOCOL_VERSION,
        "sample_id": sample_id,
        "parent_scene_id": parent_scene_id,
        "klass": klass,
        "split": split,
        "image_shape": list(image_shape),
        "total_pixels": int(total_pixels),
        "scene_seconds": round(float(scene_seconds), 3),
        "max_prob": float(probs.max()),
        "gt_pixels": gt_pixels,
        "gt_localized_eligible": localized_gt_eligible,
        "per_threshold": per_thr,
    }


def pooled_pixel_dice_iou(
    records: Sequence[dict],
    thr: float,
    klass: Optional[str] = None,
) -> Tuple[float, float]:
    key = thr_key(thr)
    tp = pred = gt = 0
    for r in records:
        if klass is not None and r.get("klass") != klass:
            continue
        per = r["per_threshold"][key]
        tp += int(per["tp_pixels"])
        pred += int(per["pred_pixels"])
        gt += int(r["gt_pixels"])
    dice = 2.0 * tp / max(pred + gt, 1)
    union = pred + gt - tp
    iou = tp / max(union, 1)
    return float(dice), float(iou)


def _require_object(per_thr_entry: dict, thr: float) -> dict:
    obj = per_thr_entry.get("object") or {}
    if not obj.get("computed"):
        raise ValueError("object metrics not computed at threshold %s" % thr)
    return obj


def m2_within_oil(records: Sequence[dict], thr: float) -> dict:
    key = thr_id(thr)
    pred_sum, fp_sum = 0, 0
    zero_counts: List[int] = []
    scenes_with = 0
    n_oil = 0
    for r in records:
        if r.get("klass") != "oil":
            continue
        n_oil += 1
        per = r["per_threshold"][key]
        tp = int(per["tp_pixels"])
        pred = int(per["pred_pixels"])
        pred_sum += pred
        fp_sum += pred - tp
        obj = _require_object(per, thr)
        z = int(obj["zero_overlap_blobs"])
        zero_counts.append(z)
        if z > 0:
            scenes_with += 1
    return {
        "pooled_fp_ratio": float(fp_sum / max(pred_sum, 1)),
        "zero_gt_blob_mean": float(np.mean(zero_counts)) if zero_counts else 0.0,
        "zero_gt_blob_median": float(np.median(zero_counts)) if zero_counts else 0.0,
        "frac_scenes_any_fp_blob": float(scenes_with / max(n_oil, 1)),
    }


def m3_false_alarms(records: Sequence[dict], thr: float) -> dict:
    key = thr_id(thr)
    out: Dict[str, Any] = {}
    for neg in ("lookalike", "no_oil"):
        rows = [r for r in records if r.get("klass") == neg]
        if not rows:
            out[neg] = None
            out["%s_reason" % neg] = "no_val_scenes"
            continue
        hit = 0
        for r in rows:
            obj = _require_object(r["per_threshold"][key], thr)
            if int(obj["pred_blobs_ge10"]) > 0:
                hit += 1
        out[neg] = float(hit / len(rows))
        out["%s_n" % neg] = len(rows)
        out["%s_hit" % neg] = hit
    return out


def m4_bootstrap_auroc(records: Sequence[dict], pos: str, neg: str) -> dict:
    rows = []
    for r in records:
        if r.get("klass") not in (pos, neg):
            continue
        rows.append((r["parent_scene_id"], 1 if r["klass"] == pos else 0, float(r["max_prob"])))
    if len(set(x[1] for x in rows)) < 2:
        return {"point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    parents = {}
    y, s = [], []
    for p, label, score in rows:
        parents.setdefault(p, []).append((label, score))
    for p, items in parents.items():
        for label, score in items:
            y.append(label)
            s.append(score)
    y_arr = np.array(y)
    s_arr = np.array(s)
    point = float(roc_auc_score(y_arr, s_arr))
    by_p: Dict[str, List[int]] = {}
    idx = 0
    for p, items in parents.items():
        by_p[p] = list(range(idx, idx + len(items)))
        idx += len(items)
    plist = list(by_p.keys())
    rng = np.random.RandomState(BOOT_SEED)
    boots = []
    for _ in range(BOOT_N):
        pick = rng.choice(plist, size=len(plist), replace=True)
        idxs = []
        for p in pick:
            idxs.extend(by_p[p])
        if len(set(y_arr[idxs])) < 2:
            continue
        boots.append(roc_auc_score(y_arr[idxs], s_arr[idxs]))
    if not boots:
        return {"point": point, "ci_lo": float("nan"), "ci_hi": float("nan")}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi)}


def m6_oil_recall(records: Sequence[dict], thr: float) -> dict:
    key = thr_id(thr)
    oil = [r for r in records if r.get("klass") == "oil"]
    empty_gt = sum(1 for r in oil if int(r.get("gt_pixels") or 0) == 0)
    tiny_gt_no_component = sum(1 for r in oil if int(r.get("gt_pixels") or 0) > 0 and not r.get("gt_localized_eligible"))
    legacy_alert = []
    localized_scene = []
    comp_num, comp_den = 0, 0
    legacy_oil_rows = []
    for r in oil:
        per = r["per_threshold"][key]
        obj = _require_object(per, thr)
        if int(r.get("gt_pixels") or 0) > 0:
            legacy_oil_rows.append(1 if int(obj["pred_blobs_ge10"]) > 0 else 0)
        if r.get("gt_localized_eligible"):
            localized_scene.append(1 if int(obj["gt_components_hit"]) > 0 else 0)
            comp_den += int(obj["gt_components_ge10"])
            comp_num += int(obj["gt_components_hit"])
    return {
        "oil_scenes_empty_gt": empty_gt,
        "oil_scenes_tiny_gt_ineligible": tiny_gt_no_component,
        "legacy_scene_alert_recall": (
            float(np.mean(legacy_oil_rows)) if legacy_oil_rows else None
        ),
        "legacy_scene_alert_denominator": "oil_with_gt_pixels_gt0",
        "localized_component_recall": float(comp_num / comp_den) if comp_den else None,
        "localized_scene_recall_eligible_denominator": len(localized_scene),
        "localized_scene_recall": float(np.mean(localized_scene)) if localized_scene else None,
    }


def _assert_pixel_grid_coverage(records: Sequence[dict], grid: Tuple[float, ...]) -> None:
    if not records:
        return
    ref = records[0]["per_threshold"]
    missing = [thr_id(t) for t in grid if thr_id(t) not in ref]
    if missing:
        raise ValueError("pixel grid missing thresholds: %s" % missing[:8])


def _assert_object_grid_coverage(records: Sequence[dict], grid: Tuple[float, ...]) -> None:
    if not records:
        return
    ref = records[0]["per_threshold"]
    missing = []
    for t in grid:
        key = thr_id(t)
        if key not in ref:
            missing.append(key)
            continue
        obj = ref[key].get("object") or {}
        if not obj.get("computed"):
            missing.append("%s(not_computed)" % key)
    if missing:
        raise ValueError("object grid missing or uncomputed thresholds: %s" % missing[:8])


def threshold_at_localized_scene_recall(
    records: Sequence[dict],
    target: float = 0.90,
    grid: Tuple[float, ...] = OBJECT_SEARCH_GRID,
) -> dict:
    oil = [r for r in records if r.get("klass") == "oil" and r.get("gt_localized_eligible")]
    if not oil:
        return {"reachable": False, "reason": "no_localized_eligible_oil_scenes", "grid_note": "object_search_grid_only"}
    _assert_object_grid_coverage(oil, grid)
    best = None
    for thr in grid:
        key = thr_id(thr)
        hits = 0
        for r in oil:
            obj = _require_object(r["per_threshold"][key], thr)
            if int(obj["gt_components_hit"]) > 0:
                hits += 1
        recall = hits / len(oil)
        if recall >= target:
            if best is None or thr > best["threshold"]:
                best = {"threshold": thr, "achieved_recall": float(recall)}
    if best is None:
        return {"reachable": False, "target": target, "grid_note": "object_search_grid_only"}
    return {"reachable": True, "target": target, "grid_note": "object_search_grid_only", **best}


def threshold_at_oil_pixel_recall(records: Sequence[dict], target: float = 0.50,
                                  grid: Tuple[float, ...] = PIXEL_GRID) -> dict:
    oil = [r for r in records if r.get("klass") == "oil"]
    if not oil:
        return {"reachable": False, "reason": "no_oil_scenes"}
    gt_pos = sum(int(r.get("gt_pixels") or 0) for r in oil)
    if gt_pos == 0:
        return {"reachable": False, "reason": "no_oil_gt_pixels"}
    _assert_pixel_grid_coverage(oil, grid)
    best = None
    for thr in sorted(grid, reverse=True):
        key = thr_id(thr)
        tp = sum(int(r["per_threshold"][key]["tp_pixels"]) for r in oil)
        recall = tp / gt_pos
        if recall >= target:
            best = {"threshold": thr, "achieved_recall": float(recall)}
            break
    if best is None:
        return {"reachable": False, "target": target, "grid_note": "pixel_grid"}
    return {"reachable": True, "target": target, "grid_note": "pixel_grid", **best}


def object_thresholds_required(
    report_threshold: float,
    oil_pixel_recall_50: dict,
) -> Tuple[float, ...]:
    """Union of fixed object-search grid plus data-dependent report/oil-50 points."""
    needed: Set[float] = set(float(t) for t in OBJECT_SEARCH_GRID)
    needed.add(float(report_threshold))
    if oil_pixel_recall_50.get("reachable"):
        needed.add(float(oil_pixel_recall_50["threshold"]))
    return tuple(sorted(needed))


def missing_object_thresholds(record: dict, required: Sequence[float]) -> List[float]:
    miss: List[float] = []
    per_thr = record.get("per_threshold") or {}
    for t in required:
        key = thr_id(t)
        per = per_thr.get(key)
        if not per:
            miss.append(float(t))
            continue
        obj = per.get("object") or {}
        if not obj.get("computed"):
            miss.append(float(t))
    return miss


def audit_object_metric_coverage(
    records: Sequence[dict],
    required: Sequence[float],
) -> List[Tuple[str, List[float]]]:
    bad: List[Tuple[str, List[float]]] = []
    for r in records:
        miss = missing_object_thresholds(r, required)
        if miss:
            bad.append((str(r.get("sample_id")), miss))
    return bad


def apply_object_metrics_to_record(
    record: dict,
    probs: np.ndarray,
    mask: np.ndarray,
    thresholds: Sequence[float],
) -> dict:
    """Add or refresh object metrics at exact thresholds; preserve pixel counts when present."""
    gt_pos = mask > 0
    gt_n, gt_labels, gt_ids = gt_component_label_ids((mask > 0).astype(np.uint8))
    out = dict(record)
    per = dict(out.get("per_threshold") or {})
    for t in thresholds:
        key = thr_id(t)
        if key not in per:
            pred = probs >= t
            per[key] = {
                "pred_pixels": int(pred.sum()),
                "tp_pixels": int((pred & gt_pos).sum()),
                "object": _object_block(False, gt_n=gt_n),
            }
        blob = metrics_at_threshold_cached(probs, gt_pos, gt_labels, gt_ids, gt_n, float(t))
        per[key]["object"] = _object_block(True, blob=blob, gt_n=gt_n)
    out["per_threshold"] = per
    return out


def evaluation_identity_hash(manifest: dict) -> str:
    """Checkpoint+protocol bound identity; VAL ids alone are insufficient."""
    skip = {"jsonl_path", "aggregation_artifact", "n_records_complete"}
    canon = {k: manifest[k] for k in sorted(manifest) if k not in skip}
    payload = json.dumps(canon, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hash_sorted_ids(ids: Iterable[str]) -> str:
    h = hashlib.sha256()
    for sid in sorted(ids):
        h.update(sid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def validate_record_provenance(rec: dict, manifest: dict) -> None:
    exp_proto = manifest.get("protocol_version")
    if rec.get("schema_version") != exp_proto:
        raise ValueError("protocol mismatch for %s" % rec.get("sample_id"))
    sid = rec.get("sample_id")
    allowed = set(manifest.get("required_sample_ids") or [])
    if allowed and sid not in allowed:
        raise ValueError("foreign or unexpected sample_id %r" % sid)
    eid = manifest.get("evaluation_id")
    if eid and rec.get("evaluation_id") not in (None, eid):
        raise ValueError("evaluation_id mismatch for %s" % sid)


def validate_manifest_compatibility(existing: dict, proposed: dict) -> None:
    """Refuse silent checkpoint/protocol drift once an evaluation has started."""
    for key in (
        "protocol_version", "experiment_id", "checkpoint_sha256", "config_sha256",
        "manifest_sha256", "required_ids_sha256", "split_path", "manifest_csv",
    ):
        if existing.get(key) != proposed.get(key):
            raise ValueError("eval manifest mismatch on %s" % key)


def iter_done_sample_ids(path: Path) -> Set[str]:
    out: Set[str] = set()
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            out.add(json.loads(ln)["sample_id"])
        except json.JSONDecodeError:
            break
    return out


def load_jsonl_records(
    path: Path,
    required_ids: Set[str],
    *,
    allow_recover_tail: bool = True,
) -> Tuple[List[dict], dict]:
    """Return complete records and recovery metadata. Fail closed on duplicates/conflicts."""
    seen: Dict[str, dict] = {}
    recovery = {"truncated_tail": False, "skipped_lines": 0}
    if not path.exists():
        return [], recovery
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            if allow_recover_tail and i == len(lines) - 1:
                recovery["truncated_tail"] = True
                recovery["skipped_lines"] = 1
                break
            raise
        sid = rec.get("sample_id")
        if not sid:
            raise ValueError("record missing sample_id")
        if sid in seen:
            raise ValueError("duplicate sample_id %r" % sid)
        seen[sid] = rec
    missing = required_ids - set(seen)
    foreign = set(seen) - required_ids
    if foreign:
        raise ValueError("foreign sample_ids: %s" % sorted(foreign)[:5])
    if missing:
        return [seen[s] for s in sorted(seen)], {**recovery, "complete": False, "missing": sorted(missing)}
    ordered = [seen[s] for s in sorted(required_ids)]
    return ordered, {**recovery, "complete": True, "n": len(ordered)}


def _operating_point_block(records: Sequence[dict], thr: float) -> Dict[str, Any]:
    gd, gi = pooled_pixel_dice_iou(records, thr)
    od, oi = pooled_pixel_dice_iou(records, thr, klass="oil")
    return {
        "threshold": float(thr),
        "M1": {"global": {"dice": gd, "iou": gi}, "oil": {"dice": od, "iou": oi}},
        "M2": m2_within_oil(records, thr),
        "M3": m3_false_alarms(records, thr),
        "M6": m6_oil_recall(records, thr),
    }


def aggregate_metrics(
    records: Sequence[dict],
    report_threshold: float,
    *,
    checkpoint_sha256: str = "",
    manifest_sha256: str = "",
) -> Dict[str, Any]:
    if not records:
        raise ValueError("no records")
    gd, gi = pooled_pixel_dice_iou(records, report_threshold)
    od, oi = pooled_pixel_dice_iou(records, report_threshold, klass="oil")
    loc90 = threshold_at_localized_scene_recall(records, 0.90)
    oil50 = threshold_at_oil_pixel_recall(records, 0.50)
    obj_required = object_thresholds_required(report_threshold, oil50)
    coverage = audit_object_metric_coverage(records, obj_required)
    if coverage:
        sample, miss = coverage[0]
        raise ValueError(
            "object metrics not computed at threshold %s (e.g. scene %s); "
            "%d/%d scenes incomplete; required object points=%s; run object-metrics completion"
            % (miss[0] if miss else "?", sample, len(coverage), len(records), list(obj_required))
        )
    metrics: Dict[str, Any] = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "report_threshold": float(report_threshold),
        "n_val_scenes": len(records),
        "checkpoint_sha256": checkpoint_sha256,
        "manifest_sha256": manifest_sha256,
        "M1": {
            "global_at_report_thr": {"dice": gd, "iou": gi},
            "oil_at_report_thr": {"dice": od, "iou": oi},
        },
        "M2": {"at_report_thr": m2_within_oil(records, report_threshold)},
        "M3": {"at_report_thr": m3_false_alarms(records, report_threshold)},
        "M4": {
            "oil_vs_lookalike": m4_bootstrap_auroc(records, "oil", "lookalike"),
            "oil_vs_no_oil": m4_bootstrap_auroc(records, "oil", "no_oil"),
        },
        "M5": {"status": "unavailable", "reason": "matched cohort not recovered in this pass"},
        "M6": {"at_report_thr": m6_oil_recall(records, report_threshold)},
        "operating_points": {
            "report_threshold": _operating_point_block(records, report_threshold),
            "localized_scene_recall_90": (
                _operating_point_block(records, loc90["threshold"])
                if loc90.get("reachable") else {**loc90, "metrics": None}
            ),
            "oil_pixel_recall_50": (
                _operating_point_block(records, oil50["threshold"])
                if oil50.get("reachable") else {**oil50, "metrics": None}
            ),
        },
        "localized_recall_90": loc90,
        "oil_pixel_recall_50": oil50,
    }
    return metrics


def repair_jsonl_to_last_valid(path: Path, *, backup_dir: Optional[Path] = None) -> dict:
    """Atomically truncate a damaged tail so resume can append safely."""
    if not path.exists():
        return {"repaired": False, "reason": "missing"}
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    trailing_partial = ""
    if raw and not raw.endswith("\n") and lines:
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            trailing_partial = lines[-1]
            lines = lines[:-1]
    if not lines and not trailing_partial:
        return {"repaired": False, "reason": "empty"}
    good = []
    damaged = None
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            json.loads(ln)
            good.append(ln)
        except json.JSONDecodeError:
            if i == len(lines) - 1 or (trailing_partial and i == len(lines) - 1):
                damaged = ln[:80]
                break
            raise ValueError("interior JSON corruption at line %d" % (i + 1))
    if trailing_partial and damaged is None:
        damaged = trailing_partial[:80]
    if damaged is None:
        return {"repaired": False, "n_valid": len(good)}
    stamp = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    bdir = backup_dir or path.parent
    bdir.mkdir(parents=True, exist_ok=True)
    backup = bdir / ("%s.damaged_%s.jsonl" % (path.stem, stamp))
    backup.write_text(raw, encoding="utf-8")
    repaired_text = "\n".join(good) + ("\n" if good else "")
    tmp = path.with_suffix(path.suffix + ".repair_tmp")
    tmp.write_text(repaired_text, encoding="utf-8")
    tmp.replace(path)
    return {"repaired": True, "n_valid": len(good), "damaged_preview": damaged, "backup": str(backup)}


A2_REF_THRESHOLD = 0.92
R1_REF_THRESHOLD = 0.91
REF_N_VAL = 386


def reference_gate_a2(metrics: dict, tol: float = 0.002) -> dict:
    g = metrics["M1"]["global_at_report_thr"]
    thr_ok = abs(float(metrics.get("report_threshold", -1)) - A2_REF_THRESHOLD) < 1e-9
    n_ok = int(metrics.get("n_val_scenes", 0)) == REF_N_VAL
    proto_ok = metrics.get("protocol_version") == EVAL_PROTOCOL_VERSION
    num_ok = abs(g["dice"] - 0.2054) <= tol and abs(g["iou"] - 0.1145) <= tol
    passed = thr_ok and n_ok and proto_ok and num_ok
    return {
        "passed": passed,
        "pass": passed,
        "target": {"dice": 0.2054, "iou": 0.1145, "threshold": A2_REF_THRESHOLD, "n_val": REF_N_VAL},
        "measured": {"threshold": metrics.get("report_threshold"), **g, "n_val_scenes": metrics.get("n_val_scenes")},
        "checks": {"threshold": thr_ok, "n_scenes": n_ok, "protocol": proto_ok, "numeric": num_ok},
    }


def reference_gate_r1(metrics: dict, tol: float = 0.002) -> dict:
    g = metrics["M1"]["global_at_report_thr"]
    thr_ok = abs(float(metrics.get("report_threshold", -1)) - R1_REF_THRESHOLD) < 1e-9
    n_ok = int(metrics.get("n_val_scenes", 0)) == REF_N_VAL
    proto_ok = metrics.get("protocol_version") == EVAL_PROTOCOL_VERSION
    num_ok = abs(g["dice"] - 0.2170) <= tol and abs(g["iou"] - 0.1217) <= tol
    passed = thr_ok and n_ok and proto_ok and num_ok
    return {
        "passed": passed,
        "pass": passed,
        "target": {"dice": 0.2170, "iou": 0.1217, "threshold": R1_REF_THRESHOLD, "n_val": REF_N_VAL},
        "measured": {"threshold": metrics.get("report_threshold"), **g, "n_val_scenes": metrics.get("n_val_scenes")},
        "checks": {"threshold": thr_ok, "n_scenes": n_ok, "protocol": proto_ok, "numeric": num_ok},
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()