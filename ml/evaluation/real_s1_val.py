"""Full-VAL (all scenes) evaluation protocol for REAL_S1 model selection.

Per scene we keep only exact counts (no probability rasters):
    * pixel confusion counts at every grid threshold (``THRESHOLDS``)
    * connected-component counts at ``OBJECT_THRESHOLDS`` (min area 100 px)
From the scene table we report, for the whole VAL split:
    1. global pixel precision / recall / Dice / IoU per threshold
    2. oil-scene-only metrics
    3. no_oil and lookalike pixel false-positive rates (+ scene flag rates)
    4. object-level precision / recall / F1
plus the operating point "max recall subject to global precision >= 0.70"
(explicitly NOT REACHABLE when no threshold meets it), a grid AP, and
class-stratified scene-bootstrap 95 % intervals (threshold re-selected inside
every replicate, so the interval includes selection noise).

All arithmetic goes through ``ml/evaluation/metrics.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ml.evaluation.metrics import (average_precision_from_counts, object_match_counts,
                                   object_metrics_from_counts,
                                   operating_point_at_min_precision,
                                   pixel_metrics_from_counts,
                                   precision_recall_from_count_table,
                                   stratified_bootstrap_weights,
                                   threshold_confusion_counts)

PROTOCOL_VERSION = "real_s1_full_val_v1"
THRESHOLDS = tuple([round(0.01 * i, 2) for i in range(1, 100)] + [0.995, 0.999])
OBJECT_THRESHOLDS = (0.3, 0.5, 0.65, 0.8, 0.9)
OBJECT_MIN_AREA = 100
OBJ_FIELDS = ("gt_objects", "gt_detected", "pred_objects", "pred_matched", "pred_positive_pixels")
CLASSES = ("oil", "no_oil", "lookalike")
MIN_PRECISION = 0.70


def scene_record(sample_id: str, klass: str, probs: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    gt = np.asarray(targets) > 0
    counts = threshold_confusion_counts(gt, probs, THRESHOLDS)
    obj = []
    for t in OBJECT_THRESHOLDS:
        o = object_match_counts(gt, probs >= np.float32(t), min_area=OBJECT_MIN_AREA)
        obj.append([o[k] for k in OBJ_FIELDS])
    return {"sample_id": sample_id, "klass": klass, "gt_pixels": int(gt.sum()),
            "n_pixels": int(gt.size), "counts": counts.tolist(), "objects": obj}


def table_from_records(records: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    records = sorted(records, key=lambda r: r["sample_id"])
    return {"sample_id": np.array([r["sample_id"] for r in records]),
            "klass": np.array([r["klass"] for r in records]),
            "gt_pixels": np.array([r["gt_pixels"] for r in records], dtype=np.int64),
            "n_pixels": np.array([r["n_pixels"] for r in records], dtype=np.int64),
            "counts": np.array([r["counts"] for r in records], dtype=np.int64),
            "objects": np.array([r["objects"] for r in records], dtype=np.int64),
            "thresholds": np.array(THRESHOLDS), "object_thresholds": np.array(OBJECT_THRESHOLDS)}


def save_table(table: Dict[str, np.ndarray], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **table)
    tmp.replace(path)


def load_table(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def append_partial(path: Path, rec: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def read_partial(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # torn last line after a hard stop
        out[r["sample_id"]] = r
    return out


# --------------------------------------------------------------------------- #
def _r(x, n=4):
    return None if x is None else round(float(x), n)


def _fpr(c):
    return c[..., 1] / np.maximum(c[..., 1] + c[..., 3], 1e-7)


def _metrics_row(c) -> Dict[str, float]:
    m = pixel_metrics_from_counts(*c)
    return {k: _r(m[k]) for k in ("precision", "recall", "dice", "iou", "false_positive_rate")}


def _object_metrics(o) -> Dict[str, float]:
    m = object_metrics_from_counts(gt_objects=o[0], gt_detected=o[1], pred_objects=o[2], pred_matched=o[3])
    return {"object_precision": _r(m["object_precision"]), "object_recall": _r(m["object_recall"]),
            "object_f1": _r(m["object_f1"]), "gt_objects": int(o[0]), "pred_objects": int(o[2])}


def _ci(samples) -> Optional[List[float]]:
    s = np.asarray([x for x in samples if x is not None and np.isfinite(x)], dtype=np.float64)
    if s.size == 0:
        return None
    return [round(float(np.percentile(s, 2.5)), 4), round(float(np.percentile(s, 97.5)), 4)]


def summarize(table: Dict[str, np.ndarray], min_precision: float = MIN_PRECISION,
              n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    th = np.asarray(table["thresholds"], dtype=np.float64)
    oth = [float(x) for x in table["object_thresholds"]]
    C = np.asarray(table["counts"], dtype=np.float64)          # (S, T, 4)
    O = np.asarray(table["objects"], dtype=np.float64)         # (S, O, 5)
    klass = np.asarray(table["klass"])
    S = C.shape[0]
    masks = {"all": np.ones(S, bool), **{k: klass == k for k in CLASSES}}
    agg = {k: C[m].sum(axis=0) for k, m in masks.items()}      # (T, 4)
    fp_total = np.maximum(agg["all"][:, 1], 1)

    per_t = []
    for j, t in enumerate(th):
        row = {"threshold": float(t), "global": _metrics_row(agg["all"][j]),
               "oil_scenes": _metrics_row(agg["oil"][j])}
        for k in ("no_oil", "lookalike"):
            row[k + "_pixel_fpr"] = _r(_fpr(agg[k][j]), 6)
            row[k + "_share_of_fp"] = _r(agg[k][j, 1] / fp_total[j])
        per_t.append(row)

    op_global = operating_point_at_min_precision(agg["all"], th, min_precision)
    op_oil = operating_point_at_min_precision(agg["oil"], th, min_precision)
    prec_g, rec_g = precision_recall_from_count_table(agg["all"])
    dice_g = 2 * agg["all"][:, 0] / np.maximum(2 * agg["all"][:, 0] + agg["all"][:, 1] + agg["all"][:, 2], 1e-7)
    if op_global["reachable"]:
        report_j = int(np.argmin(np.abs(th - op_global["threshold"])))
        report_rule = "max global recall s.t. global precision >= %.2f" % min_precision
    else:
        report_j = int(np.argmax(dice_g))
        report_rule = ("precision target NOT REACHABLE; reporting the max-global-Dice threshold")
    t_rep = float(th[report_j])
    oj = int(np.argmin(np.abs(np.asarray(oth) - t_rep)))

    objects = {}
    for i, t in enumerate(oth):
        o_all = O[:, i].sum(axis=0)
        flags = {}
        for k in CLASSES:
            m = masks[k] & ((k != "oil") | (np.asarray(table["gt_pixels"]) > 0))
            flags[k + "_scenes_flagged_frac"] = _r(np.mean(O[m, i, 4] > 0)) if m.any() else None
        objects[str(t)] = {**_object_metrics(o_all), **flags}

    # ---- class-stratified scene bootstrap --------------------------------- #
    W = stratified_bootstrap_weights(klass, n_boot=n_boot, seed=seed)       # (B, S)
    Cb = {k: np.einsum("bs,stk->btk", W[:, m], C[m]) for k, m in masks.items()}
    Ob = np.einsum("bs,sk->bk", W, O[:, oj])
    boot = {"reachable_frac": [], "recall_at_p": [], "threshold_at_p": [], "ap_grid": [],
            "fixed": {k: [] for k in ("precision", "recall", "dice", "iou", "oil_precision",
                                     "oil_recall", "no_oil_fpr", "lookalike_fpr",
                                     "object_precision", "object_recall", "object_f1")}}
    for b in range(n_boot):
        op = operating_point_at_min_precision(Cb["all"][b], th, min_precision)
        boot["reachable_frac"].append(1.0 if op["reachable"] else 0.0)
        boot["recall_at_p"].append(op["recall"] if op["reachable"] else 0.0)
        boot["threshold_at_p"].append(op["threshold"] if op["reachable"] else None)
        boot["ap_grid"].append(average_precision_from_counts(Cb["all"][b]))
        g = pixel_metrics_from_counts(*Cb["all"][b, report_j])
        o = pixel_metrics_from_counts(*Cb["oil"][b, report_j])
        f = boot["fixed"]
        for k in ("precision", "recall", "dice", "iou"):
            f[k].append(g[k])
        f["oil_precision"].append(o["precision"])
        f["oil_recall"].append(o["recall"])
        f["no_oil_fpr"].append(float(_fpr(Cb["no_oil"][b, report_j])))
        f["lookalike_fpr"].append(float(_fpr(Cb["lookalike"][b, report_j])))
        om = object_metrics_from_counts(*Ob[b, :4])
        f["object_precision"].append(om["object_precision"])
        f["object_recall"].append(om["object_recall"])
        f["object_f1"].append(om["object_f1"])

    ap = average_precision_from_counts(agg["all"])
    rep = per_t[report_j]
    summary = {
        "protocol": PROTOCOL_VERSION, "n_scenes": int(S),
        "scenes_by_class": {k: int(masks[k].sum()) for k in CLASSES},
        "gt_positive_fraction": _r((agg["all"][0, 0] + agg["all"][0, 2]) / max(agg["all"][0].sum(), 1), 6),
        "min_precision_target": min_precision,
        "operating_point_global": {k: (_r(v) if isinstance(v, float) else v) for k, v in op_global.items()},
        "operating_point_oil_scenes": {k: (_r(v) if isinstance(v, float) else v) for k, v in op_oil.items()},
        "ap_grid_global": _r(ap), "ap_grid_oil_scenes": _r(average_precision_from_counts(agg["oil"])),
        "max_global_precision": _r(float(np.max(np.where((agg["all"][:, 0] + agg["all"][:, 1]) > 0, prec_g, 0)))),
        "report_threshold": t_rep, "report_rule": report_rule,
        "at_report_threshold": {
            "global": rep["global"], "oil_scenes": rep["oil_scenes"],
            "no_oil_pixel_fpr": rep["no_oil_pixel_fpr"], "lookalike_pixel_fpr": rep["lookalike_pixel_fpr"],
            "lookalike_share_of_fp": rep["lookalike_share_of_fp"],
            "objects_at_threshold": oth[oj], "objects": objects[str(oth[oj])]},
        "at_threshold_0.5": {k: v for k, v in per_t[int(np.argmin(np.abs(th - 0.5)))].items()},
        "objects_by_threshold": objects,
        "bootstrap": {
            "n_boot": n_boot, "seed": seed, "unit": "scene (class-stratified)",
            "precision_target_reachable_frac": _r(np.mean(boot["reachable_frac"])),
            "recall_at_min_precision_ci95": _ci(boot["recall_at_p"]),
            "threshold_at_min_precision_ci95": _ci(boot["threshold_at_p"]),
            "ap_grid_global_ci95": _ci(boot["ap_grid"]),
            "at_report_threshold_ci95": {k: _ci(v) for k, v in boot["fixed"].items()},
            "note": "scenes may share acquisitions; intervals can be optimistic",
        },
        "by_threshold": per_t,
    }
    summary["selection_key"] = selection_key(summary)
    return summary


def selection_key(summary: Dict[str, Any]) -> List[float]:
    """Lexicographic model-selection key on full VAL (higher is better):
    (precision target reachable?, recall at the target, grid AP)."""
    op = summary["operating_point_global"]
    reach = 1.0 if op.get("reachable") else 0.0
    return [reach, float(op.get("recall") or 0.0) if reach else 0.0, float(summary["ap_grid_global"] or 0.0)]


def headline(summary: Dict[str, Any]) -> str:
    op = summary["operating_point_global"]
    if op.get("reachable"):
        s = "R@P>=%.2f=%.4f (thr %.2f)" % (op["min_precision"], op["recall"], op["threshold"])
    else:
        s = "P>=%.2f NOT REACHABLE (max P %.4f @%.2f)" % (op["min_precision"], op["max_precision"],
                                                          op["max_precision_threshold"])
    r = summary["at_report_threshold"]
    return ("%s | AP_grid=%.4f | @%.2f: P=%.4f R=%.4f Dice=%.4f | oil P=%.4f R=%.4f | "
            "FPR no_oil=%.5f lookalike=%.5f | obj F1=%.4f"
            % (s, summary["ap_grid_global"], summary["report_threshold"], r["global"]["precision"],
               r["global"]["recall"], r["global"]["dice"], r["oil_scenes"]["precision"],
               r["oil_scenes"]["recall"], r["no_oil_pixel_fpr"], r["lookalike_pixel_fpr"],
               r["objects"]["object_f1"]))
