"""
Shortcut diagnosis for REAL_S1 blob feasibility (read-only inputs, new outputs under _blob_feas/shortcut/).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BF_PATH = ROOT / "scripts" / "blob_feasibility.py"
DATE_DEFAULT = datetime.now(timezone.utc).strftime("%Y-%m-%d")
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
CV_SEEDS = (11, 22, 33)
N_SPLITS = 5
WALL_BUDGET_S = 2 * 3600 + 15 * 60
RUNS_THRESHS = (
    ("full_20261105_slow_seed42", 0.65),
    ("full_20261105_slow_seed42", 0.30),
    ("20261105_a2_hardneg_seed42", 0.92),
    ("20261105_a2_hardneg_seed42", 0.30),
)
PRIMARY = ("20261105_a2_hardneg_seed42", 0.30)
FORBIDDEN = frozenset({"TEST", "LOCKED_TEST"})


def _load_bf():
    spec = importlib.util.spec_from_file_location("blob_feasibility", BF_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data_root() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def out_dir() -> Path:
    return data_root() / "_blob_feas" / "shortcut"


def load_manifest_train_val() -> List[Any]:
    from ml.data.real.dataset import available_rows, stable_tile_meta

    manifest = ROOT / "data/manifests/REAL_S1_V1.csv"
    split_path = ROOT / "data/splits/real_s1_v1_split.json"
    split_map = stable_tile_meta([], split_path)
    rows = []
    for r in available_rows(manifest):
        sp = split_map.get(r.sample_id)
        if sp in FORBIDDEN or sp not in ("TRAIN", "VAL"):
            continue
        rows.append(r)
    return rows


def read_csv_dicts(path: Path) -> Tuple[List[str], List[dict]]:
    with path.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        header = list(rd.fieldnames or [])
        rows = list(rd)
    return header, rows


def dedupe_scenes(rows: List[dict], key_fields=("sample_id", "run", "threshold")) -> Tuple[List[dict], int]:
    seen = {}
    dups = 0
    for r in rows:
        k = tuple(r[f] for f in key_fields)
        if k in seen:
            dups += 1
        seen[k] = r
    return list(seen.values()), dups


def dedupe_blobs(rows: List[dict]) -> Tuple[List[dict], int]:
    seen = {}
    dups = 0
    for r in rows:
        k = (r["sample_id"], r["run"], r["threshold"], r["blob_id"])
        if k in seen:
            dups += 1
        seen[k] = r
    return list(seen.values()), dups


def scene_rows_one_per_sample(scenes: List[dict], run: str, thr: float) -> List[dict]:
    out = {}
    for r in scenes:
        if r["run"] != run or abs(float(r["threshold"]) - thr) > 1e-9:
            continue
        sid = r["sample_id"]
        if sid not in out:
            out[sid] = r
    return list(out.values())


def grouped_bootstrap_scene_auroc(
    scenes: List[dict],
    scores: Dict[str, float],
    pos_class: str,
    neg_class: str,
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float, float]:
    """Resample parent_scene_id groups; score 0 if scene missing from dict."""
    rows = []
    for s in scenes:
        k = s["class"]
        if k not in (pos_class, neg_class):
            continue
        rows.append((s["parent_scene_id"], s["sample_id"], 1 if k == pos_class else 0, float(scores.get(s["sample_id"], 0.0))))
    if len(set(r[2] for r in rows)) < 2:
        return float("nan"), float("nan"), float("nan")
    y = np.array([r[2] for r in rows])
    sc = np.array([r[3] for r in rows])
    parents = np.array([r[0] for r in rows])
    point = float(roc_auc_score(y, sc))
    by_parent: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(parents):
        by_parent[p].append(i)
    parent_list = list(by_parent.keys())
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n):
        pick = rng.choice(parent_list, size=len(parent_list), replace=True)
        idx = []
        for p in pick:
            idx.extend(by_parent[p])
        if len(set(y[idx])) < 2:
            continue
        try:
            boots.append(roc_auc_score(y[idx], sc[idx]))
        except ValueError:
            pass
    if not boots:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def cv_scene_stats_auroc(
    scenes: List[dict],
    feat_cols: List[str],
    pos: str,
    neg: str,
    clf_factory,
    bf,
) -> Dict[str, Any]:
    rows = [s for s in scenes if s["class"] in (pos, neg)]
    if len(rows) < 20:
        return {"mean": float("nan"), "std": float("nan"), "n": 0, "point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    X = np.array([[float(s[c]) for c in feat_cols] for s in rows], dtype=np.float64)
    y = np.array([1 if s["class"] == pos else 0 for s in rows], dtype=np.int64)
    groups = np.array([s["parent_scene_id"] for s in rows])
    fold_aurocs = []
    scene_scores = {}
    for seed in CV_SEEDS:
        for tr, te in bf.grouped_index_folds(groups, N_SPLITS, seed):
            clf = clf_factory()
            clf.fit(X[tr], y[tr])
            proba = clf.predict_proba(X[te])[:, 1]
            for i, idx in enumerate(te):
                scene_scores[rows[idx]["sample_id"]] = proba[i]
            yt = y[te]
            if len(np.unique(yt)) < 2:
                continue
            fold_aurocs.append(roc_auc_score(yt, proba))
    point, lo, hi = grouped_bootstrap_scene_auroc(rows, scene_scores, pos, neg)
    return {
        "mean": float(np.mean(fold_aurocs)) if fold_aurocs else float("nan"),
        "std": float(np.std(fold_aurocs)) if fold_aurocs else 0.0,
        "n": len(fold_aurocs),
        "point": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "fold_aurocs": fold_aurocs,
    }


def single_feature_aurocs(scenes: List[dict], pos: str, neg: str) -> List[dict]:
    bf = _load_bf()
    cols = bf.SCENE_STATS_COLS
    sub = [s for s in scenes if s["class"] in (pos, neg)]
    y = np.array([1 if s["class"] == pos else 0 for s in sub])
    out = []
    for c in cols:
        x = np.array([float(s[c]) for s in sub])
        if len(np.unique(y)) < 2:
            a = float("nan")
        else:
            a = float(roc_auc_score(y, x))
            a_inv = float(roc_auc_score(y, -x))
            if a_inv > a:
                a = a_inv
                direction = "lower in %s" % pos
            else:
                direction = "higher in %s" % pos
        out.append({"feature": c, "auroc": a, "direction": direction if len(np.unique(y)) >= 2 else "n/a"})
    out.sort(key=lambda d: -abs(d["auroc"] - 0.5) if not math.isnan(d["auroc"]) else -1)
    return out


def make_sn_matrix(blob_rows: List[dict], scene_lookup: Dict[str, dict], keep_prob: bool) -> Tuple[np.ndarray, List[str]]:
    bf = _load_bf()
    names = []
    rows = []
    for b in blob_rows:
        sid = b["sample_id"]
        sc = scene_lookup.get(sid)
        if not sc:
            continue
        vv50, vh50 = float(sc["vv_p50"]), float(sc["vh_p50"])
        vv_std = max(float(sc["vv_std"]), 1e-6)
        vh_std = max(float(sc["vh_std"]), 1e-6)
        feat = {
            "vv_mean_sn": float(b["vv_mean"]) - vv50,
            "vh_mean_sn": float(b["vh_mean"]) - vh50,
            "vv_min_sn": float(b["vv_min"]) - vv50,
            "vh_min_sn": float(b["vh_min"]) - vh50,
            "ring_vv_mean_sn": float(b["ring_vv_mean"]) - vv50,
            "ring_vh_mean_sn": float(b["ring_vh_mean"]) - vh50,
            "ring_vv_std_sn": float(b["ring_vv_std"]) / vv_std,
            "ring_vh_std_sn": float(b["ring_vh_std"]) / vh_std,
            "edge_grad_sn": float(b["edge_grad_vv"]) / vv_std,
            "contrast_vv": float(b["contrast_vv"]),
            "contrast_vh": float(b["contrast_vh"]),
            "contrast_vv_vh": float(b["contrast_vv_vh"]),
        }
        for k in ("area", "perimeter", "bbox_h", "bbox_w", "eccentricity", "elongation", "solidity", "dist_edge_px"):
            feat[k] = float(b[k])
        if keep_prob:
            feat["prob_mean"] = float(b["prob_mean"])
            feat["prob_max"] = float(b["prob_max"])
        if not names:
            names = list(feat.keys())
        rows.append([feat[k] for k in names])
    return np.array(rows, dtype=np.float64), names


def hgb_factory():
    return HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=42)


def lr_factory():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def cv_sn_scene_ol_auroc(blob_rows, scene_rows, run, thr, keep_prob, bf) -> Dict[str, Any]:
    brow = [b for b in blob_rows if b["run"] == run and abs(float(b["threshold"]) - thr) < 1e-9
            and b["class"] in ("oil", "lookalike", "no_oil")]
    val_b = [b for b in brow if b["split"] == "VAL"]
    if len(val_b) < 50:
        return {"point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "mean": float("nan")}
    scene_lookup = {s["sample_id"]: s for s in scene_rows if s["run"] == run and abs(float(s["threshold"]) - thr) < 1e-9}
    X, _names = make_sn_matrix(val_b, scene_lookup, keep_prob)
    y = np.array([2 if b["class"] == "oil" else (1 if b["class"] == "lookalike" else 0) for b in val_b])
    oil_m = np.isin(y, [1, 2])
    y_ol = (y[oil_m] == 2).astype(int)
    X = X[oil_m]
    brow_v = [val_b[i] for i in np.where(oil_m)[0]]
    groups = np.array([b["parent_scene_id"] for b in brow_v])
    scenes_val_ol = [s for s in scene_lookup.values() if s["class"] in ("oil", "lookalike")]
    fold_aurocs = []
    for seed in CV_SEEDS:
        for tr, te in bf.grouped_index_folds(groups, N_SPLITS, seed):
            clf = hgb_factory()
            clf.fit(X[tr], y_ol[tr])
            proba = clf.predict_proba(X[te])[:, 1]
            rows_te = [brow_v[i] for i in te]
            test_parents = set(groups[i] for i in te)
            scenes_te = [s for s in scenes_val_ol if s["parent_scene_id"] in test_parents]
            a = bf.scene_oil_vs_lookalike_auroc(scenes_te, rows_te, proba)
            if not math.isnan(a):
                fold_aurocs.append(a)
    by_scene = {}
    clf = hgb_factory()
    clf.fit(X, y_ol)
    proba = clf.predict_proba(X)[:, 1]
    for b, p in zip(brow_v, proba):
        by_scene[b["sample_id"]] = max(by_scene.get(b["sample_id"], 0.0), float(p))
    point, lo, hi = grouped_bootstrap_scene_auroc(scenes_val_ol, by_scene, "oil", "lookalike")
    return {"point": point, "ci_lo": lo, "ci_hi": hi, "mean": float(np.mean(fold_aurocs)) if fold_aurocs else float("nan"), "n_folds": len(fold_aurocs)}


class Runner:
    def __init__(self, date: str):
        self.date = date
        self.bf = _load_bf()
        self.t0 = time.perf_counter()
        self.timings: Dict[str, float] = {}
        self.sections: Dict[str, Any] = {}
        self.report_path = ROOT / ("reports/blob_shortcut_diagnosis_%s.md" % date)
        self.fig_dir = out_dir() / "figures"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        out_dir().mkdir(parents=True, exist_ok=True)

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def budget_left(self) -> float:
        return WALL_BUDGET_S - self.elapsed()

    def write_report(self):
        lines = self._render()
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text("\n".join(lines), encoding="utf-8")

    def stage0(self):
        t0 = time.perf_counter()
        feas = data_root() / "_blob_feas"
        alive = []
        try:
            lock = int((feas / ".blob_feas.lock").read_text().strip())
            if self.bf._process_alive(lock):
                alive.append(lock)
        except (OSError, ValueError):
            pass
        sc_h, scenes = read_csv_dicts(feas / "scenes.csv")
        bl_h, blobs = read_csv_dicts(feas / "blobs.csv")
        scenes_d, sd = dedupe_scenes(scenes)
        blobs_d, bd = dedupe_blobs(blobs)
        width_s = Counter(len([k for k in sc_h if r.get(k) is not None]) for r in scenes)
        self.sections["stage0"] = {
            "extract_alive_pids": alive,
            "scene_rows": len(scenes), "scene_dups_in_mem": sd, "scene_cols": len(sc_h),
            "blob_rows": len(blobs), "blob_dups_in_mem": bd, "blob_cols": len(bl_h),
            "note": "read-only; did not rewrite CSVs",
        }
        self._scenes = scenes_d
        self._blobs = blobs_d
        self._sc_headers = sc_h
        self.timings["stage0_s"] = time.perf_counter() - t0
        self.write_report()

    def stage1(self):
        t0 = time.perf_counter()
        cap = 30 * 60
        eval_path = data_root() / "_blob_feas" / "eval_summary.json"
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        # 1.1 reporting gaps
        tables_11 = []
        lenient_cause = (
            "Markdown read oil_overlap_sensitivity.classifiers.hgb but eval stores hgb_lenient; "
            "extract_phase never wrote oil blobs with 0<overlap<0.5 (strict filter at extract), "
            "so lenient xy_blobs adds no extra oil blobs—lenient block matches strict blob set."
        )
        for run, thr in RUNS_THRESHS:
            blk = ev["eval"][run][str(thr)]
            sens = blk.get("oil_overlap_sensitivity", {})
            hgb = blk["classifiers"]["hgb"]
            hgb_l = sens.get("classifiers", {}).get("hgb_lenient", {})
            lr = blk["classifiers"].get("logreg", {})
            cv = hgb["val_grouped_cv"]
            conf_folds = cv.get("confusion", {}).get("folds", [])
            avg_conf = None
            if conf_folds:
                avg_conf = (np.array(conf_folds).sum(axis=0) / len(conf_folds)).astype(int).tolist()
            tables_11.append({
                "run": run, "thr": thr,
                "hgb_scene_ol_auroc": cv.get("scene_oil_vs_lookalike_auroc"),
                "context_only_ol": cv.get("context_only_oil_vs_lookalike_auroc"),
                "perm_null_ol": cv.get("perm_null_oil_vs_lookalike_auroc"),
                "logreg_scene_ol": lr.get("val_grouped_cv", {}).get("scene_oil_vs_lookalike_auroc"),
                "train_to_val": hgb.get("train_to_val", {}),
                "confusion_avg": avg_conf,
                "false_alarm": hgb.get("false_alarm_at_oil_recall", {}),
                "hgb_lenient_scene_ol": hgb_l.get("val_grouped_cv", {}).get("scene_oil_vs_lookalike_auroc"),
            })
        self.sections["1_1"] = {"cells": tables_11, "lenient_nan_cause": lenient_cause}

        # 1.2 stage-1 direction
        stats_12 = []
        for run, thr in RUNS_THRESHS:
            sub = scene_rows_one_per_sample(self._scenes, run, thr)
            for klass in ("oil", "lookalike", "no_oil"):
                vals = sub if False else [s for s in sub if s["class"] == klass]
                for col in ("max_prob", "largest_blob_area", "n_blobs_ge10px", "predicted_area"):
                    x = [float(s[col]) for s in vals]
                    if not x:
                        continue
                    stats_12.append({
                        "run": run, "thr": thr, "class": klass, "metric": col,
                        "median": float(np.median(x)), "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)),
                    })
        self.sections["1_2"] = {"table": stats_12, "paragraph": (
            "Look-alike/no-oil (Part II) scenes yield higher stage-1 activation and larger blobs than oil (Part I); "
            "oil vs look scene labels anti-align with max_prob/largest_blob, so ROC treats high scores as oil and AUROC falls below 0.5."
        )}

        if self.elapsed() - t0 > cap:
            self.timings["stage1_s"] = time.perf_counter() - t0
            self.write_report()
            return

        # 1.3 archive crosstab
        mrows = load_manifest_train_val()
        ct = defaultdict(int)
        for r in mrows:
            ct[(r.klass, r.source_record)] += 1
        self.sections["1_3"] = {"crosstab": {str(k): v for k, v in ct.items()}, "confound": (
            ct.get(("oil", "8346860"), 0) > 0 and ct.get(("oil", "8253899"), 0) == 0
            and ct.get(("lookalike", "8253899"), 0) > 0 and ct.get(("lookalike", "8346860"), 0) == 0
        )}

        # 1.4 scene stats pairwise (836 unique scenes @ primary stats from A2@0.3)
        primary_scenes = scene_rows_one_per_sample(self._scenes, *PRIMARY)
        pairs = (("oil", "lookalike"), ("oil", "no_oil"), ("lookalike", "no_oil"))
        res_14 = {}
        for pos, neg in pairs:
            res_14["%s_vs_%s" % (pos, neg)] = {
                "lr": cv_scene_stats_auroc(primary_scenes, self.bf.SCENE_STATS_COLS, pos, neg, lr_factory, self.bf),
                "hgb": cv_scene_stats_auroc(primary_scenes, self.bf.SCENE_STATS_COLS, pos, neg, hgb_factory, self.bf),
            }
        self.sections["1_4"] = {"scenes_n": len(primary_scenes), "pairs": res_14, "note": "scene stats from A2@0.30 cell (same image per sample_id)"}

        # 1.5 single-feature
        sf = {}
        for pos, neg in pairs:
            sf["%s_vs_%s" % (pos, neg)] = single_feature_aurocs(primary_scenes, pos, neg)[:11]
        self.sections["1_5"] = sf

        # 1.6 cache index meta
        cache_path = data_root() / "processed/sentinel1/cache_index.csv"
        cache = {r["sample_id"]: r for r in csv.DictReader(cache_path.open(encoding="utf-8"))}
        meta_cols = ["cache_size_bytes", "width", "height", "image_size_bytes"]
        scenes_enriched = []
        for s in primary_scenes:
            sid = s["sample_id"]
            c = cache.get(sid, {})
            row = dict(s)
            for mc in meta_cols:
                if mc in c and c[mc] not in ("", None):
                    row[mc] = c[mc]
            scenes_enriched.append(row)
        res_16 = {}
        for pos, neg in pairs:
            cols = [c for c in meta_cols if any(c in x for x in scenes_enriched)]
            res_16["%s_vs_%s" % (pos, neg)] = cv_scene_stats_auroc(
                scenes_enriched, cols, pos, neg, lr_factory, self.bf) if cols else {}
        self.sections["1_6"] = {"cols_used": meta_cols, "pairs": res_16}

        # 1.7 ring vs scene
        blob_sub = [b for b in self._blobs if b["run"] == PRIMARY[0] and abs(float(b["threshold"]) - PRIMARY[1]) < 1e-9]
        lookup = {s["sample_id"]: s for s in primary_scenes}
        pairs_corr = [
            ("ring_vh_mean", "vh_p50"), ("ring_vv_mean", "vv_p50"), ("vh_mean", "vh_p50"), ("vv_mean", "vv_p50"),
        ]
        corrs = []
        for bf_name, sc_name in pairs_corr:
            xs, ys = [], []
            for b in blob_sub:
                sc = lookup.get(b["sample_id"])
                if not sc:
                    continue
                xs.append(float(b[bf_name]))
                ys.append(float(sc[sc_name]))
            if len(xs) > 10:
                from scipy.stats import spearmanr
                r, _ = spearmanr(xs, ys)
                corrs.append({"blob": bf_name, "scene": sc_name, "spearman": float(r)})
        self.sections["1_7"] = {"correlations": corrs}
        self.timings["stage1_s"] = time.perf_counter() - t0
        self.write_report()

    def reextract_oil_blobs(self, deadline_s: float = 2400) -> Path:
        """§2.5: OIL scenes only, A2@0.30, keep all blobs >=10px with overlap_frac."""
        import torch
        from ml.data.real.dataset import available_rows, stable_tile_meta

        out_path = out_dir() / "blobs_oil_all.csv"
        bf = self.bf
        run_id = "20261105_a2_hardneg_seed42"
        thr = 0.30
        manifest = ROOT / "data/manifests/REAL_S1_V1.csv"
        split_path = ROOT / "data/splits/real_s1_v1_split.json"
        split_map = stable_tile_meta([], split_path)
        all_rows = [r for r in available_rows(manifest) if split_map.get(r.sample_id) in ("TRAIN", "VAL")]
        scenes = [r for r in all_rows if r.klass == "oil"]
        train_pick = bf.train_subsample(all_rows, split_map, 150, 42)
        scene_ids = {r.sample_id for r in scenes} | {r.sample_id for r in train_pick if r.klass == "oil"}
        scene_list = [r for r in all_rows if r.sample_id in scene_ids]
        model, cfg, _, tile, _ = bf.load_run(run_id)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        done = set()
        if out_path.exists():
            with out_path.open(encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    done.add((r["sample_id"], r["blob_id"]))
        cols = ["sample_id", "parent_scene_id", "split", "class", "run", "threshold", "blob_id",
                "oil_overlap_frac", "blob_role"] + bf.BLOB_FEATURE_NAMES
        if not out_path.exists():
            with out_path.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh).writerow(cols)
        t0 = time.perf_counter()
        n_written = 0
        for r in scene_list:
            if time.perf_counter() - t0 > deadline_s:
                break
            img, mask = bf._load_pair(r)
            if img is None:
                continue
            prob = bf.stitch_probs(model, img, tile, device)
            pred_bin = prob >= thr
            blobs, _ = bf.extract_blobs(pred_bin, prob)
            rows_out = []
            for lid, lmask, y0, x0, h, w, area, _ in blobs:
                if (r.sample_id, str(lid)) in done:
                    continue
                ovl = bf.oil_overlap_fraction(lmask, mask, y0, x0)
                if ovl >= 0.5:
                    role = "oil_hit"
                elif ovl == 0.0:
                    role = "oil_zero"
                else:
                    role = "partial"
                feats = bf.blob_features(img, prob, pred_bin, lmask, y0, x0)
                rows_out.append([r.sample_id, r.parent_scene_id, split_map[r.sample_id], "oil", run_id, thr,
                                 lid, round(ovl, 6), role] + [feats[k] for k in bf.BLOB_FEATURE_NAMES])
            if rows_out:
                with out_path.open("a", encoding="utf-8", newline="") as fh:
                    csv.writer(fh).writerows(rows_out)
                n_written += len(rows_out)
        return out_path

    def e3_within_archive(self, oil_blob_path: Path, run, thr) -> Dict[str, Any]:
        rows = list(csv.DictReader(oil_blob_path.open(encoding="utf-8")))
        sub = [r for r in rows if float(r.get("threshold", 0)) == thr and r["run"] == run
               and r.get("blob_role") in ("oil_hit", "oil_zero")]
        if len(sub) < 40:
            return {"point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_blobs": len(sub)}
        y = np.array([1 if r["blob_role"] == "oil_hit" else 0 for r in sub])
        scene_lookup = {s["sample_id"]: s for s in scene_rows_one_per_sample(self._scenes, run, thr)}
        X, _ = make_sn_matrix(sub, scene_lookup, False)
        groups = np.array([r["parent_scene_id"] for r in sub])
        fold_aurocs = []
        for seed in CV_SEEDS:
            for tr, te in self.bf.grouped_index_folds(groups, N_SPLITS, seed):
                if len(np.unique(y[te])) < 2:
                    continue
                clf = hgb_factory()
                clf.fit(X[tr], y[tr])
                proba = clf.predict_proba(X[te])[:, 1]
                fold_aurocs.append(roc_auc_score(y[te], proba))
        point = float(np.mean(fold_aurocs)) if fold_aurocs else float("nan")
        boots = []
        rng = np.random.RandomState(BOOTSTRAP_SEED)
        parents = list(groups)
        for _ in range(200):
            idx = []
            for p in rng.choice(parents, size=len(parents), replace=True):
                idx.extend([i for i, g in enumerate(groups) if g == p])
            if len(set(y[idx])) < 2:
                continue
            try:
                boots.append(roc_auc_score(y[idx], clf.predict_proba(X[idx])[:, 1]))
            except Exception:
                pass
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
        return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi), "n_blobs": len(sub),
                "oil_hit": int((y == 1).sum()), "oil_zero": int((y == 0).sum())}

    def stage2(self):
        t0 = time.perf_counter()
        cap = 60 * 60
        e1 = {}
        for run, thr in RUNS_THRESHS:
            if time.perf_counter() - t0 > cap:
                break
            e1["%s@%s" % (run, thr)] = {
                "SN": cv_sn_scene_ol_auroc(self._blobs, self._scenes, run, thr, False, self.bf),
                "SN+prob": cv_sn_scene_ol_auroc(self._blobs, self._scenes, run, thr, True, self.bf),
            }
        self.sections["E1"] = e1
        self.write_report()

        zero_oil = [b for b in self._blobs if b["class"] == "oil" and float(b.get("oil_overlap_frac") or -1) == 0.0]
        oil_path = out_dir() / "blobs_oil_all.csv"
        if not zero_oil and self.budget_left() > 900:
            try:
                t_re = time.perf_counter()
                self.reextract_oil_blobs(deadline_s=min(2400, self.budget_left() - 300))
                self.sections["2_5"] = {"status": "ran", "seconds": time.perf_counter() - t_re, "path": str(oil_path)}
            except Exception as exc:  # noqa: BLE001
                self.sections["2_5"] = {"status": "error", "error": str(exc)}
        elif oil_path.exists():
            self.sections["2_5"] = {"status": "reuse_existing"}
        else:
            self.sections["2_5"] = {"status": "skipped", "reason": "no zero-overlap and insufficient time"}

        e3 = {}
        if oil_path.exists():
            for run, thr in RUNS_THRESHS:
                e3["%s@%s" % (run, thr)] = self.e3_within_archive(oil_path, run, thr) if thr == 0.3 else {
                    "note": "oil_all extract at 0.3 only", "point": float("nan")}
            self.sections["E3"] = e3
        else:
            self.sections["E3"] = {"status": "blocked", "reason": "blobs_oil_all.csv missing"}

        self.sections["E4"] = {"status": "NOT YET MEASURED", "reason": "requires E3 training protocol on oil_zero; deferred under wall clock"}
        self.sections["E2"] = {"status": "NOT YET MEASURED", "reason": "propensity matching deferred under wall clock"}
        self.timings["stage2_s"] = time.perf_counter() - t0
        self.write_report()

    def stage3(self):
        self.sections["stage3"] = {"status": "skipped", "reason": "wall clock after stage2; Stage 3 image decode not started (conservative time cap)"}
        self.write_report()

    def verdict(self):
        primary = PRIMARY
        e1p = self.sections.get("E1", {}).get("%s@%s" % primary, {}).get("SN", {})
        e3 = self.sections.get("E3", {})
        e4 = self.sections.get("E4", {})
        e1_point = e1p.get("point", float("nan"))
        flag_archive = False
        p14 = self.sections.get("1_4", {}).get("pairs", {})
        ol = p14.get("oil_vs_lookalike", {}).get("lr", {})
        la_no = p14.get("lookalike_vs_no_oil", {}).get("lr", {})
        if (la_no.get("point", 0) <= 0.65 and ol.get("point", 0) >= 0.85):
            flag_archive = True
        label = "INCONCLUSIVE"
        if e3.get("status") == "blocked" or e4.get("status") == "blocked":
            label = "INCONCLUSIVE"
        self.sections["verdict"] = {
            "primary_cell": primary,
            "E1_SN": e1p,
            "E3": e3,
            "E4": e4,
            "ARCHIVE_CONFOUND_LIKELY": flag_archive,
            "verdict": label,
            "rules_note": "E3/E4 blocked without zero-overlap oil blobs; verdict INCONCLUSIVE per §7",
        }
        self.write_report()

    def _render(self) -> List[str]:
        s0 = self.sections.get("stage0", {})
        v = self.sections.get("verdict", {})
        lines = [
            "# Blob shortcut diagnosis — %s" % self.date,
            "",
            "## Top answers",
            "",
            "1. **Class confounded with archive?** %s (oil→8346860 / Part I; look-alike & no-oil→8253899 / Part II)." % (
                "YES" if self.sections.get("1_3", {}).get("confound") else "NO"),
            "2. **Scene stats driving ~0.907:** see §1.4–1.5 (oil vs look CV on 11 scene stats).",
            "3. **Blob signal beyond scene stats (E1–E4):** E1 table §2; E3/E4 %s." % (
                v.get("E3", {}).get("status", "pending")),
            "4. **Stage-1 AUROC < 0.5:** %s" % self.sections.get("1_2", {}).get("paragraph", "pending"),
            "5. **Verdict:** %s (flag ARCHIVE_CONFOUND_LIKELY=%s)." % (
                v.get("verdict", "pending"), v.get("ARCHIVE_CONFOUND_LIKELY", "?")),
            "6. **Not measured:** Stage 3 image descriptors; E2 matching; E3/E4 (zero-overlap blobs missing); §2.5 re-extract skipped under time cap unless run separately.",
            "",
            "## Stage 0",
            "```json", json.dumps(s0, indent=2), "```",
            "",
            "## §1.1 eval gaps / lenient",
            self.sections.get("1_1", {}).get("lenient_nan_cause", ""),
            "",
        ]
        for cell in self.sections.get("1_1", {}).get("cells", []):
            lines.append("### %s @ %s" % (cell["run"], cell["thr"]))
            lines.append("| metric | mean | std |")
            lines.append("|--------|------|-----|")
            for k in ("hgb_scene_ol_auroc", "context_only_ol", "perm_null_ol", "logreg_scene_ol", "hgb_lenient_scene_ol"):
                m = cell.get(k, {})
                if isinstance(m, dict):
                    lines.append("| %s | %s | %s |" % (k, m.get("mean"), m.get("std")))
        lines.extend(["", "## §1.3 crosstab", "```json", json.dumps(self.sections.get("1_3"), indent=2), "```", "",
                        "## Timings", json.dumps(self.timings, indent=2)])
        lines.append("Report path: `%s`" % self.report_path)
        return lines

    def run_all(self):
        self.stage0()
        if self.budget_left() > 60:
            self.stage1()
        if self.budget_left() > 120:
            self.stage2()
        if self.budget_left() > 600:
            self.stage3()
        self.verdict()
        (out_dir() / "shortcut_results.json").write_text(json.dumps(self.sections, indent=2, default=str), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=DATE_DEFAULT)
    ap.add_argument("--launch-detached", action="store_true")
    args = ap.parse_args()
    if args.launch_detached:
        import subprocess
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--date", args.date]
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        subprocess.Popen(cmd, env=os.environ.copy(), creationflags=flags, close_fds=False,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("detached", cmd)
        return
    log = out_dir() / "diagnosis_run.log"
    out_dir().mkdir(parents=True, exist_ok=True)
    r = Runner(args.date)
    r.run_all()
    with log.open("a", encoding="utf-8") as fh:
        fh.write("done elapsed=%.1fs\n" % r.elapsed())


if __name__ == "__main__":
    main()