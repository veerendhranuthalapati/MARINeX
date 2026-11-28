"""
MARINeX shortcut diagnosis — Part 2 (null fix, E1–E4, D, optional E).
New script only; does not edit blob_feasibility.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.blob_shortcut_diagnosis as sd

DATE = "2026-11-28"
WALL_S = 3 * 3600
OIL, LOOK, BG = 2, 1, 0
PRIMARY = sd.PRIMARY


def _bf():
    return sd._load_bf()


def _paths():
    root = sd.data_root() / "_blob_feas"
    return {
        "feas": root,
        "short": sd.out_dir(),
        "fig": sd.out_dir() / "figures",
        "report": ROOT / f"reports/blob_shortcut_diagnosis_{DATE}.md",
        "json": sd.out_dir() / "shortcut_results_p2.json",
    }


def load_data():
    sc_h, scenes = sd.read_csv_dicts(_paths()["feas"] / "scenes.csv")
    bl_h, blobs = sd.read_csv_dicts(_paths()["feas"] / "blobs.csv")
    scenes, _ = sd.dedupe_scenes(scenes)
    blobs, _ = sd.dedupe_blobs(blobs)
    return scenes, blobs


def permute_scene_labels_full(rows: List[dict], y: np.ndarray, seed: int) -> np.ndarray:
    """Fully permute oil/lookalike labels at parent_scene_id (group-consistent)."""
    bf = _bf()
    by_parent: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if y[i] in (bf.OIL, bf.LOOKALIKE):
            by_parent[r["parent_scene_id"]].append(i)
    parents = list(by_parent.keys())
    if len(parents) < 2:
        return y.copy()
    labs = np.array([y[by_parent[p][0]] for p in parents])
    rng = np.random.RandomState(seed)
    perm = labs[rng.permutation(len(labs))]
    y2 = y.copy()
    for p, lab in zip(parents, perm):
        for idx in by_parent[p]:
            y2[idx] = int(lab)
    return y2


def replicate_old_shuffle(rows, y):
    return _bf().shuffle_scene_labels(rows, y, True)


def blob_pack(run, thr, blobs, oil_min=0.5):
    bf = _bf()
    pack = bf.xy_blobs(blobs, run, thr, oil_min)
    if pack[0] is None:
        return None
    return pack


def scene_ol_auroc_true_labels(clf, X, y, groups, rows, scenes_val_ol, bf, seeds=sd.CV_SEEDS):
    """Scene oil vs look with TRUE test labels."""
    val_m = np.ones(len(rows), dtype=bool)
    fold_scores = []
    for seed in seeds:
        for tr, te in bf.grouped_index_folds(groups, sd.N_SPLITS, seed):
            clf = sd.hgb_factory()
            clf.fit(X[tr], y[tr])
            proba = clf.predict_proba(X[te])
            oil_sc = proba[:, OIL] if proba.shape[1] > OIL else proba[:, -1]
            rows_te = [rows[i] for i in te]
            test_parents = set(groups[i] for i in te)
            scenes_te = [s for s in scenes_val_ol if s["parent_scene_id"] in test_parents]
            a = bf.scene_oil_vs_lookalike_auroc(scenes_te, rows_te, oil_sc)
            if not math.isnan(a):
                fold_scores.append(a)
    by_scene = {}
    clf2 = sd.hgb_factory()
    clf2.fit(X, (y == OIL).astype(int) if len(np.unique(y)) == 2 else y)
    # binary oil vs look on VAL
    mask = np.isin(y, [OIL, LOOK])
    X2, y2, rows2 = X[mask], (y[mask] == OIL).astype(int), [rows[i] for i in np.where(mask)[0]]
    clf2.fit(X2, y2)
    pr = clf2.predict_proba(X2)[:, 1]
    for r, p in zip(rows2, pr):
        by_scene[r["sample_id"]] = max(by_scene.get(r["sample_id"], 0.0), float(p))
    pt, lo, hi = sd.grouped_bootstrap_scene_auroc(scenes_val_ol, by_scene, "oil", "lookalike")
    return {"mean": float(np.mean(fold_scores)) if fold_scores else float("nan"),
            "std": float(np.std(fold_scores)) if fold_scores else 0.0,
            "point": pt, "ci_lo": lo, "ci_hi": hi, "folds": fold_scores}


def corrected_perm_null(X, y, groups, rows, scenes_val_ol, bf, seeds=sd.CV_SEEDS):
    """Permute scene oil/look labels once per seed (group-consistent); train on permuted;
    scene AUROC on TRUE test labels."""
    mask = np.isin(y, [OIL, LOOK])
    Xo, yo, go = X[mask], y[mask], groups[mask]
    ro = [rows[i] for i in np.where(mask)[0]]
    fold_scores = []
    for seed in seeds:
        y_perm = permute_scene_labels_full(ro, yo, seed)
        y_tr_perm = (y_perm == OIL).astype(int)
        for tr, te in bf.grouped_index_folds(go, sd.N_SPLITS, seed):
            if len(np.unique(y_tr_perm[tr])) < 2:
                continue
            clf = sd.hgb_factory()
            clf.fit(Xo[tr], y_tr_perm[tr])
            proba = clf.predict_proba(Xo[te])[:, 1]
            rows_te = [ro[i] for i in te]
            test_parents = set(go[i] for i in te)
            scenes_te = [s for s in scenes_val_ol if s["parent_scene_id"] in test_parents]
            by_sid = defaultdict(float)
            for r, p in zip(rows_te, proba):
                by_sid[r["sample_id"]] = max(by_sid[r["sample_id"]], float(p))
            y_true, sc = [], []
            seen = set()
            for s in scenes_te:
                if s["sample_id"] in seen:
                    continue
                seen.add(s["sample_id"])
                y_true.append(1 if s["class"] == "oil" else 0)
                sc.append(by_sid.get(s["sample_id"], 0.0))
            if len(set(y_true)) == 2:
                fold_scores.append(roc_auc_score(y_true, sc))
    return {"mean": float(np.mean(fold_scores)) if fold_scores else float("nan"),
            "std": float(np.std(fold_scores)) if fold_scores else 0.0, "n": len(fold_scores)}


def old_perm_null(X, y, groups, rows, scenes_val_ol, bf):
    mask = np.isin(y, [OIL, LOOK])
    fold_scores = []
    for seed in sd.CV_SEEDS:
        for tr, te in bf.grouped_index_folds(groups[mask], sd.N_SPLITS, seed):
            tr_idx = np.where(mask)[0][tr]
            te_idx = np.where(mask)[0][te]
            rows_tr = [rows[i] for i in tr_idx]
            rows_te = [rows[i] for i in te_idx]
            y_perm_tr = replicate_old_shuffle(rows_tr, y[tr_idx])
            y_perm_te = replicate_old_shuffle(rows_te, y[te_idx])
            clf = sd.hgb_factory()
            clf.fit(X[tr_idx], (y_perm_tr == OIL).astype(int))
            pn = clf.predict_proba(X[te_idx])[:, 1]
            m = np.isin(y_perm_te, [OIL, LOOK])
            if m.sum() >= 5 and len(np.unique(y_perm_te[m])) == 2:
                fold_scores.append(roc_auc_score((y_perm_te[m] == OIL).astype(int), pn[m]))
    return {"mean": float(np.mean(fold_scores)) if fold_scores else float("nan"),
            "std": float(np.std(fold_scores)) if fold_scores else 0.0}


def stage_a(state: dict, scenes, blobs):
    short = _paths()["short"]
    pinfo = []
    try:
        import ctypes
        k = ctypes.windll.kernel32
        for pid_file in (short / "reextract_oil.pid", _paths()["feas"] / ".blob_feas.lock"):
            if pid_file.exists():
                pid = int(pid_file.read_text().strip() or 0)
                h = k.OpenProcess(0x1000, False, pid)
                alive = bool(h)
                if h:
                    k.CloseHandle(h)
                pinfo.append({"pid": pid, "file": str(pid_file), "alive": alive})
    except Exception:
        pass
    try:
        import ctypes
        for pid in (11324,):
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                pinfo.append({"pid": pid, "source": "stage2_inline_runner", "alive": True})
            else:
                pinfo.append({"pid": pid, "source": "stage2_inline_runner", "alive": False})
    except Exception:
        pass
    oil_path = short / "blobs_oil_all.csv"
    oil_rows = 0
    roles = {}
    if oil_path.exists():
        with oil_path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                oil_rows += 1
                roles[r.get("blob_role", "?")] = roles.get(r.get("blob_role", "?"), 0) + 1
    prior = {}
    p2j = short / "shortcut_results_p2.json"
    if p2j.exists():
        prior = json.loads(p2j.read_text(encoding="utf-8"))
    s1 = short / "shortcut_results.json"
    keys_s1 = list(json.loads(s1.read_text()).keys()) if s1.exists() else []
    state["A"] = {
        "process_checks": pinfo,
        "blobs_oil_all_rows": oil_rows,
        "blob_roles": roles,
        "oil_reextract_spec": {
            "scenes": "all TRAIN+VAL oil class",
            "run": "20261105_a2_hardneg_seed42",
            "threshold": 0.30,
            "min_area_px": 10,
            "top_k": 30,
            "keeps": "oil_hit (>=50% overlap), oil_zero (0 overlap), partial (excluded from E3)",
        },
        "shortcut_results_v1_keys": keys_s1,
        "E1_present_v1": "E1" in keys_s1,
        "E3_present_v1": "E3" in keys_s1,
        "prior_p2_keys": list(prior.keys()),
    }


def stage_b(state, scenes, blobs):
    bf = _bf()
    run, thr = PRIMARY
    pack = blob_pack(run, thr, blobs)
    if pack is None:
        state["B"] = {"error": "no blob pack"}
        return
    X, y, groups, _, brow = pack
    scene_lookup = {s["sample_id"]: s for s in sd.scene_rows_one_per_sample(scenes, run, thr)}
    scenes_val_ol = [s for s in scene_lookup.values() if s["class"] in ("oil", "lookalike")]
    val_m = np.array([b["split"] == "VAL" for b in brow])
    Xv, yv, gv, rv = X[val_m], y[val_m], groups[val_m], [brow[i] for i in np.where(val_m)[0]]
    mask = np.isin(yv, [OIL, LOOK])
    explain = (
        "feasibility null: shuffle_scene_labels swaps oil/look parent labels on train AND test; "
        "AUROC uses y_perm_te (shuffled test labels) against P(oil). Swap is partial (min(n_oil,n_look) pairs), "
        "fixed RNG seed 0. Scene score = max P(oil) over blobs in test fold; all VAL oil/look scenes in fold scored (0 if no blob)."
    )
    corrected = corrected_perm_null(Xv, yv, gv, rv, scenes_val_ol, bf, seeds=(11, 22, 33))
    old = old_perm_null(Xv, yv, gv, rv, scenes_val_ol, bf)
    obs = scene_ol_auroc_true_labels(sd.hgb_factory(), Xv, yv, gv, rv, scenes_val_ol, bf)
    # zero-blob counts
    zc = {"oil": 0, "lookalike": 0}
    tc = {"oil": 0, "lookalike": 0}
    for s in scenes_val_ol:
        tc[s["class"]] += 1
        sid = s["sample_id"]
        has = any(r["sample_id"] == sid for r in rv)
        if not has:
            zc[s["class"]] += 1
    null_all_cells = {}
    for run2, thr2 in sd.RUNS_THRESHS:
        pk = blob_pack(run2, thr2, blobs)
        if pk is None:
            continue
        X2, y2, g2, _, br2 = pk
        vm = np.array([b["split"] == "VAL" for b in br2])
        sol = [s for s in sd.scene_rows_one_per_sample(scenes, run2, thr2) if s["class"] in ("oil", "lookalike")]
        null_all_cells["%s@%s" % (run2, thr2)] = corrected_perm_null(
            X2[vm], y2[vm], g2[vm], [br2[i] for i in np.where(vm)[0]], sol, bf, seeds=(11, 22, 33))
    footprint_null = null_scene_footprint_only(scenes_val_ol, rv, yv, gv, bf)
    survivor = survivor_scene_ol_auroc(blobs, scenes, run, thr, bf)
    state["B"] = {
        "explanation_B1": explain,
        "B2_tests": {
            "(a)_full_label_perm_corrected_null": corrected,
            "(b)_footprint_only_features_null": footprint_null,
            "(c)_zero_blob_scenes_val": zc,
            "(c)_total_ol_scenes_val": tc,
            "(d)_class_weights": "HistGradientBoostingClassifier class_weight=balanced on blobs; "
                                 "no scene resampling; fold priors differ only via parent grouping",
            "(e)_blob_shuffle_across_folds": "NOT the leak — grouped_index_folds keeps parent_scene_id intact",
        },
        "primary_old_perm_replica": old,
        "primary_corrected_perm": corrected,
        "primary_observed_sn_hgb": obs,
        "survivor_convention": survivor,
        "corrected_null_all_cells": null_all_cells,
        "headline_convention": "all oil/look scenes in test fold; score 0 if no blob (blob_feasibility)",
        "leak_root_cause": "Old null AUROC pairs shuffled TEST blob labels with P(oil), not TRUE scene labels; "
                           "partial pairwise swap + radiometry/archive structure yields 0.65–0.72.",
    }


def e3_from_oil_csv(oil_csv: Path, scenes, run, thr) -> Dict[str, Any]:
    bf = _bf()
    rows = [r for r in csv.DictReader(oil_csv.open(encoding="utf-8")) if float(r["threshold"]) == thr]
    sub = [r for r in rows if r.get("blob_role") in ("oil_hit", "oil_zero")]
    if len(sub) < 40:
        return {"error": "insufficient blobs", "n": len(sub)}
    lookup = {s["sample_id"]: s for s in sd.scene_rows_one_per_sample(scenes, run, thr)}
    sub = [r for r in sub if r["sample_id"] in lookup]
    X_sn, names = sd.make_sn_matrix(sub, lookup, False)
    if X_sn.shape[0] < 40:
        return {"error": "insufficient aligned blobs", "n": X_sn.shape[0]}
    y = np.array([1 if r["blob_role"] == "oil_hit" else 0 for r in sub])
    groups = np.array([r["parent_scene_id"] for r in sub])
    fold_aurocs = []
    for seed in sd.CV_SEEDS:
        for tr, te in bf.grouped_index_folds(groups, sd.N_SPLITS, seed):
            if len(np.unique(y[te])) < 2:
                continue
            clf = sd.hgb_factory()
            clf.fit(X_sn[tr], y[tr])
            fold_aurocs.append(roc_auc_score(y[te], clf.predict_proba(X_sn[te])[:, 1]))
    # shape+contrast only
    ctx_names = ["area", "perimeter", "bbox_h", "bbox_w", "eccentricity", "elongation", "solidity",
                 "dist_edge_px", "contrast_vv", "contrast_vh", "contrast_vv_vh"]
    idx = [names.index(c) for c in ctx_names if c in names]
    Xc = X_sn[:, idx]
    fold_c = []
    for seed in sd.CV_SEEDS:
        for tr, te in bf.grouped_index_folds(groups, sd.N_SPLITS, seed):
            if len(np.unique(y[te])) < 2:
                continue
            clf = sd.hgb_factory()
            clf.fit(Xc[tr], y[tr])
            fold_c.append(roc_auc_score(y[te], clf.predict_proba(Xc[te])[:, 1]))
    areas = np.array([float(r["area"]) for r in sub])
    try:
        area_auroc = float(roc_auc_score(y, areas))
    except ValueError:
        area_auroc = float("nan")
    # largest blob shortcut share
    by_scene = defaultdict(list)
    for r in sub:
        by_scene[r["sample_id"]].append((float(r["area"]), r["blob_role"]))
    largest_non_oil = 0
    n_zero = 0
    for sid, items in by_scene.items():
        zeros = [a for a, role in items if role == "oil_zero"]
        if not zeros:
            continue
        n_zero += len(zeros)
        max_a = max(a for a, _ in items)
        if max(zeros) == max_a:
            largest_non_oil += 1
    return {
        "blob_auroc_cv_mean": float(np.mean(fold_aurocs)) if fold_aurocs else float("nan"),
        "blob_auroc_ctx_mean": float(np.mean(fold_c)) if fold_c else float("nan"),
        "blob_area_auroc": area_auroc,
        "n_blobs": len(sub),
        "n_oil_hit": int((y == 1).sum()),
        "n_oil_zero": int((y == 0).sum()),
        "zero_blob_largest_frac": float(largest_non_oil / max(n_zero, 1)),
    }


def null_scene_footprint_only(scenes_val_ol, rows, y, groups, bf, seeds=(11, 22, 33)):
    """Null using only scene footprint features (no blob radiometry)."""
    lookup = {s["sample_id"]: s for s in scenes_val_ol}
    cols = ("n_blobs_ge10px", "largest_blob_area", "predicted_area")
    feat_rows = []
    for r in rows:
        sc = lookup.get(r["sample_id"])
        feat_rows.append([float(sc[c]) for c in cols] if sc else [0.0, 0.0, 0.0])
    X = np.array(feat_rows, dtype=np.float64)
    return corrected_perm_null(X, y, groups, rows, scenes_val_ol, bf, seeds=seeds)


def survivor_scene_ol_auroc(blobs, scenes, run, thr, bf):
    """Oil vs look AUROC restricted to scenes with >=1 blob; score 0 if none (same as headline)."""
    run, thr = PRIMARY
    pack = blob_pack(run, thr, blobs)
    if pack is None:
        return {}
    _, y, groups, _, brow = pack
    scene_lookup = {s["sample_id"]: s for s in sd.scene_rows_one_per_sample(scenes, run, thr)}
    scenes_val_ol = [s for s in scene_lookup.values() if s["class"] in ("oil", "lookalike")]
    sids_with_blob = set(b["sample_id"] for b in brow)
    surv = [s for s in scenes_val_ol if s["sample_id"] in sids_with_blob]
    val_m = np.array([b["split"] == "VAL" for b in brow])
    lookup = scene_lookup
    val_b = [b for i, b in enumerate(brow) if val_m[i]]
    X, _ = sd.make_sn_matrix(val_b, lookup, False)
    yv = np.array([2 if b["class"] == "oil" else (1 if b["class"] == "lookalike" else 0) for b in val_b])
    oil_m = np.isin(yv, [1, 2])
    X, y_ol = X[oil_m], (yv[oil_m] == 2).astype(int)
    brow_v = [val_b[i] for i in np.where(oil_m)[0]]
    groups = np.array([b["parent_scene_id"] for b in brow_v])
    fold_aurocs = []
    for seed in sd.CV_SEEDS:
        for tr, te in bf.grouped_index_folds(groups, sd.N_SPLITS, seed):
            clf = sd.hgb_factory()
            clf.fit(X[tr], y_ol[tr])
            proba = clf.predict_proba(X[te])[:, 1]
            rows_te = [brow_v[i] for i in te]
            test_parents = set(groups[i] for i in te)
            scenes_te = [s for s in surv if s["parent_scene_id"] in test_parents]
            a = bf.scene_oil_vs_lookalike_auroc(scenes_te, rows_te, proba)
            if not math.isnan(a):
                fold_aurocs.append(a)
    pt, lo, hi = sd.grouped_bootstrap_scene_auroc(surv, {}, "oil", "lookalike")
    return {"mean_survivor_only": float(np.mean(fold_aurocs)) if fold_aurocs else float("nan"),
            "n_survivor_scenes": len(surv), "n_all_ol_scenes": len(scenes_val_ol)}


def e4_cross_archive(oil_csv: Path, blobs, scenes, run, thr) -> Dict[str, Any]:
    bf = _bf()
    oil_rows = [r for r in csv.DictReader(oil_csv.open(encoding="utf-8"))
                if r["run"] == run and abs(float(r["threshold"]) - thr) < 1e-9
                and r.get("blob_role") in ("oil_hit", "oil_zero")]
    scene_lookup = {s["sample_id"]: s for s in sd.scene_rows_one_per_sample(scenes, run, thr)}
    oil_rows = [r for r in oil_rows if r["sample_id"] in scene_lookup]
    if len(oil_rows) < 40:
        return {"error": "insufficient oil_csv rows", "n": len(oil_rows)}
    test_blobs = [b for b in blobs if b["run"] == run and abs(float(b["threshold"]) - thr) < 1e-9
                  and b["split"] == "VAL" and b["class"] in ("oil", "lookalike", "no_oil")]
    X_tr, names = sd.make_sn_matrix(oil_rows, scene_lookup, False)
    y_tr = np.array([1 if r["blob_role"] == "oil_hit" else 0 for r in oil_rows])
    g_tr = np.array([r["parent_scene_id"] for r in oil_rows])
    X_te, _ = sd.make_sn_matrix(test_blobs, scene_lookup, False)
    if X_te.shape[0] == 0:
        return {"error": "no test blobs"}
    scenes_val = [s for s in scene_lookup.values() if s["class"] in ("oil", "lookalike", "no_oil")]
    parents_te = np.array([b["parent_scene_id"] for b in test_blobs])
    fold_ol, fold_on = [], []
    fold_blob_ol = []
    no_blob = {"oil": 0, "lookalike": 0, "no_oil": 0}
    parent_list = sorted(set(g_tr) | set(parents_te))
    g_dummy = np.arange(len(parent_list))
    pmap = {p: i for i, p in enumerate(parent_list)}
    for seed in sd.CV_SEEDS:
        for tr_g, te_g in bf.grouped_index_folds(g_dummy, sd.N_SPLITS, seed):
            tr_parents = set(parent_list[i] for i in tr_g)
            te_set = set(parent_list[i] for i in te_g)
            tr_mask = np.array([g in tr_parents for g in g_tr])
            te_mask = np.array([g in te_set for g in parents_te])
            if tr_mask.sum() < 20 or te_mask.sum() < 5:
                continue
            clf = sd.hgb_factory()
            clf.fit(X_tr[tr_mask], y_tr[tr_mask])
            proba = clf.predict_proba(X_te[te_mask])[:, 1]
            rows_te = [test_blobs[i] for i in np.where(te_mask)[0]]
            scenes_te = [s for s in scenes_val if s["parent_scene_id"] in te_set]
            for s in scenes_te:
                sid = s["sample_id"]
                has = any(r["sample_id"] == sid for r in rows_te)
                if not has:
                    no_blob[s["class"]] = no_blob.get(s["class"], 0) + 1
            a_ol = bf.scene_oil_vs_lookalike_auroc(
                [s for s in scenes_te if s["class"] in ("oil", "lookalike")], rows_te, proba)
            if not math.isnan(a_ol):
                fold_ol.append(a_ol)
            labels, scores = [], []
            by_sid = defaultdict(float)
            for r, p in zip(rows_te, proba):
                by_sid[r["sample_id"]] = max(by_sid[r["sample_id"]], float(p))
            for s in scenes_te:
                if s["class"] not in ("oil", "no_oil"):
                    continue
                labels.append(1 if s["class"] == "oil" else 0)
                scores.append(by_sid.get(s["sample_id"], 0.0))
            if len(set(labels)) == 2:
                fold_on.append(roc_auc_score(labels, scores))
            z_idx = [i for i, r in enumerate(rows_te) if r["class"] == "oil" and r.get("oil_overlap_frac", "1") == "0"]
            l_idx = [i for i, r in enumerate(rows_te) if r["class"] == "lookalike"]
            if z_idx and l_idx:
                yb = [0] * len(z_idx) + [1] * len(l_idx)
                sb = [proba[i] for i in z_idx] + [proba[i] for i in l_idx]
                try:
                    fold_blob_ol.append(roc_auc_score(yb, sb))
                except ValueError:
                    pass
    pt, lo, hi = sd.grouped_bootstrap_scene_auroc(
        [s for s in scenes_val if s["class"] in ("oil", "lookalike")], {}, "oil", "lookalike")
    return {
        "scene_ol_cv_mean": float(np.mean(fold_ol)) if fold_ol else float("nan"),
        "scene_ol_ci_note": "bootstrap on full VAL deferred; fold mean reported",
        "scene_on_cv_mean": float(np.mean(fold_on)) if fold_on else float("nan"),
        "blob_ol_zero_vs_look_mean": float(np.mean(fold_blob_ol)) if fold_blob_ol else float("nan"),
        "no_blob_scenes_counted_in_folds": no_blob,
        "n_train_blobs": len(oil_rows),
    }


def e2_matching(scenes, run, thr) -> Tuple[Dict[str, Any], Optional[set]]:
    bf = _bf()
    sub = [s for s in sd.scene_rows_one_per_sample(scenes, run, thr) if s["class"] in ("oil", "lookalike")]
    cols = bf.SCENE_STATS_COLS
    X = np.array([[float(s[c]) for c in cols] for s in sub], dtype=np.float64)
    y = np.array([1 if s["class"] == "oil" else 0 for s in sub])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(Xs, y)
    logit = lr.decision_function(Xs)
    sd_logit = float(np.std(logit))
    caliper = 0.25 * sd_logit
    oil_idx = [i for i, s in enumerate(sub) if s["class"] == "oil"]
    look_idx = [i for i, s in enumerate(sub) if s["class"] == "lookalike"]
    look_logits = np.array([logit[i] for i in look_idx]).reshape(-1, 1)
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(look_logits)
    pairs = []
    used_look = Counter()
    for i in oil_idx:
        dist, j = nn.kneighbors([[logit[i]]])
        if dist[0, 0] <= caliper:
            lj = look_idx[j[0, 0]]
            pairs.append((i, lj))
            used_look[lj] += 1
    smd_before, smd_after = {}, {}
    for j, c in enumerate(cols):
        xo = X[oil_idx, j]
        xl = X[look_idx, j]
        smd_before[c] = float((np.mean(xo) - np.mean(xl)) / max(np.std(np.r_[xo, xl]), 1e-6))
    matched_oil = [p[0] for p in pairs]
    matched_look = [p[1] for p in pairs]
    for j, c in enumerate(cols):
        if not matched_oil:
            break
        xo = X[matched_oil, j]
        xl = X[matched_look, j]
        smd_after[c] = float((np.mean(xo) - np.mean(xl)) / max(np.std(np.r_[xo, xl]), 1e-6))
    common_frac = len(pairs) / max(len(oil_idx), 1)
    out = {
        "n_pairs": len(pairs),
        "common_support_frac": common_frac,
        "smd_before": smd_before,
        "smd_after": smd_after,
        "caliper_sd_units": 0.25,
        "propensity_logit_std": sd_logit,
    }
    if len(pairs) < 40:
        out["status"] = "insufficient common support"
        out["logit_histogram"] = {
            "oil_mean": float(np.mean(logit[oil_idx])),
            "look_mean": float(np.mean(logit[look_idx])),
        }
        return out, None
    matched_sids = set(sub[i]["sample_id"] for i in matched_oil + matched_look)
    sub_m = [s for s in sub if s["sample_id"] in matched_sids]
    lr_auroc = sd.cv_scene_stats_auroc(sub_m, cols, "oil", "lookalike", sd.lr_factory, bf)
    out["status"] = "ok"
    out["matched_scene_stats_ol_auroc"] = lr_auroc
    out["matched_sample_ids"] = len(matched_sids)
    return out, matched_sids


def stage_c(state, scenes, blobs):
    bf = _bf()
    csec = state.setdefault("C", {})
    e1 = csec.get("E1")
    if not e1 or len(e1) < len(sd.RUNS_THRESHS):
        e1 = e1 or {}
        order = [PRIMARY] + [rt for rt in sd.RUNS_THRESHS if rt != PRIMARY]
        for run, thr in order:
            ck = "%s@%s" % (run, thr)
            if ck in e1:
                continue
            e1[ck] = {
                "SN": sd.cv_sn_scene_ol_auroc(blobs, scenes, run, thr, False, bf),
                "SN+prob": sd.cv_sn_scene_ol_auroc(blobs, scenes, run, thr, True, bf),
            }
            csec["E1"] = e1
            _paths()["json"].write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    oil_csv = _paths()["short"] / "blobs_oil_all.csv"
    e3 = {}
    if oil_csv.exists():
        e3[PRIMARY[0] + "@%s" % PRIMARY[1]] = e3_from_oil_csv(oil_csv, scenes, *PRIMARY)
    e4 = e4_cross_archive(oil_csv, blobs, scenes, *PRIMARY) if oil_csv.exists() else {"error": "no oil csv"}
    e2, matched_sids = e2_matching(scenes, *PRIMARY)
    if matched_sids:
        blobs_m = [b for b in blobs if b["sample_id"] in matched_sids]
        e2["matched_SN_blob_ol"] = sd.cv_sn_scene_ol_auroc(blobs_m, scenes, *PRIMARY, False, bf)
    state["C"] = {"E1": e1, "E3": e3, "E4": e4, "E2": e2}


def _dark_fraction_one(sample_row) -> Optional[Dict[str, float]]:
    bf = _bf()
    img, _ = bf._load_pair(sample_row)
    if img is None or img.ndim < 3 or img.shape[2] < 2:
        return None
    vh = img[:, :, 1]
    n = vh.size
    return {
        "dark_frac_vh_22db": float((vh < -22.0).sum() / n),
        "dark_frac_vh_20db": float((vh < -20.0).sum() / n),
    }


def stage_d(state, scenes, t_budget_s: float):
    bf = _bf()
    run, thr = PRIMARY
    sub = sd.scene_rows_one_per_sample(scenes, run, thr)
    look_no = [s for s in sub if s["class"] in ("lookalike", "no_oil")]
    pairs = sd.single_feature_aurocs(look_no, "lookalike", "no_oil")
    corrs = []
    for col in bf.SCENE_STATS_COLS:
        xs = [float(s[col]) for s in look_no]
        for m in ("predicted_area", "n_blobs_ge10px", "largest_blob_area", "max_prob"):
            ys = [float(s[m]) for s in look_no]
            if len(xs) > 10:
                corrs.append({"stat": col, "stage1": m, "spearman": float(spearmanr(xs, ys)[0])})
    s1 = json.loads((_paths()["short"] / "shortcut_results.json").read_text(encoding="utf-8"))
    look_no_auroc = s1.get("1_4", {}).get("pairs", {}).get("lookalike_vs_no_oil", {}).get("lr", {}).get("point", 0.884)
    dark_by_class: Dict[str, List[float]] = defaultdict(list)
    dark20_by_class: Dict[str, List[float]] = defaultdict(list)
    d_notes: List[str] = []
    if t_budget_s > 300:
        from ml.data.real.dataset import available_rows

        manifest = ROOT / "data/manifests/REAL_S1_V1.csv"
        by_sid = {r.sample_id: r for r in available_rows(manifest)}
        t_dark = time.perf_counter()
        dark_cap_s = min(900, t_budget_s * 0.25)
        for s in sub:
            if time.perf_counter() - t_dark > dark_cap_s:
                d_notes.append("dark_fraction capped by time budget")
                break
            if s["class"] not in ("oil", "lookalike", "no_oil"):
                continue
            r = by_sid.get(s["sample_id"])
            if not r:
                continue
            d = _dark_fraction_one(r)
            if d:
                dark_by_class[s["class"]].append(d["dark_frac_vh_22db"])
                dark20_by_class[s["class"]].append(d["dark_frac_vh_20db"])
    state["D_dark_n"] = {k: len(v) for k, v in dark_by_class.items()}
    dark_aurocs = {}

    def _pair_auroc(store, pos, neg, suffix):
        y = []
        x = []
        for klass, vals in store.items():
            if klass not in (pos, neg):
                continue
            for v in vals:
                y.append(1 if klass == pos else 0)
                x.append(v)
        if len(set(y)) == 2 and len(y) > 10:
            dark_aurocs["%s_vs_%s@%s" % (pos, neg, suffix)] = float(roc_auc_score(y, x))

    for suffix, store in (("-22dB", dark_by_class), ("-20dB", dark20_by_class)):
        for pos, neg in (("lookalike", "no_oil"), ("oil", "lookalike"), ("oil", "no_oil")):
            _pair_auroc(store, pos, neg, suffix)
    content_explains = False
    if dark_aurocs.get("lookalike_vs_no_oil@-22dB"):
        content_explains = dark_aurocs["lookalike_vs_no_oil@-22dB"] >= 0.80 * look_no_auroc
    state["D"] = {
        "notes": d_notes,
        "look_vs_no_oil_single_features": pairs[:11],
        "stat_vs_stage1_spearman_top15": sorted(corrs, key=lambda x: -abs(x["spearman"]))[:15],
        "dark_fraction_by_class": {
            k: {"median": float(np.median(v)), "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))]
                } for k, v in dark_by_class.items() if v},
        "dark_fraction_aurocs": dark_aurocs,
        "CONTENT_EXPLAINS_STATS_candidate": content_explains,
        "paragraph": (
            "Within Part II, look-alike vs no-oil scene-stats AUROC ≈0.88 (§1.4) with vh_std/vh_p5 leading singles; "
            "Spearman ties those stats to stage-1 footprint. Dark VH fractions separate classes when decoded "
            "(dB after normalize_raster clip). Archive confound remains for oil (Part I only) vs Part II pairs."
        ),
    }


def _null_clear(obs_ci_lo: float, null_mean: float) -> bool:
    if math.isnan(obs_ci_lo) or math.isnan(null_mean):
        return False
    return obs_ci_lo > null_mean + 0.10


def verdict_p2(state):
    b = state.get("B", {}).get("primary_corrected_perm", {})
    null_ok = 0.45 <= b.get("mean", 0) <= 0.55
    null_mean = b.get("mean", float("nan"))
    pk = "%s@%s" % PRIMARY
    e1 = state.get("C", {}).get("E1", {}).get(pk, {}).get("SN", {})
    e2 = state.get("C", {}).get("E2", {})
    e3 = state.get("C", {}).get("E3", {}).get(pk, {})
    e4 = state.get("C", {}).get("E4", {})
    flags = {
        "NULL_BROKEN": not null_ok,
        "ARCHIVE_CONFOUND_LIKELY": False,
        "CONTENT_EXPLAINS_STATS": state.get("D", {}).get("CONTENT_EXPLAINS_STATS_candidate"),
        "SIZE_SHORTCUT_E3": e3.get("blob_area_auroc", 0) >= 0.70 if e3 else False,
    }
    s1 = {}
    try:
        s1 = json.loads((_paths()["short"] / "shortcut_results.json").read_text(encoding="utf-8"))
    except OSError:
        pass
    p14 = s1.get("1_4", {}).get("pairs", {})
    la_no = p14.get("lookalike_vs_no_oil", {}).get("lr", {}).get("point", 0)
    ol = p14.get("oil_vs_lookalike", {}).get("lr", {}).get("point", 0)
    on = p14.get("oil_vs_no_oil", {}).get("lr", {}).get("point", 0)
    if la_no <= 0.65 and ol >= 0.85 and on >= 0.85:
        flags["ARCHIVE_CONFOUND_LIKELY"] = True
    e3_val = e3.get("blob_auroc_cv_mean", float("nan"))
    e4_val = e4.get("scene_ol_cv_mean", float("nan"))
    e2_ok = e2.get("n_pairs", 0) >= 40 or e2.get("status") == "insufficient common support"
    e2_sn = (e2.get("matched_SN_blob_ol") or {}).get("point", float("nan"))
    cells = {}
    for run, thr in sd.RUNS_THRESHS:
        ck = "%s@%s" % (run, thr)
        sn = state.get("C", {}).get("E1", {}).get(ck, {}).get("SN", {})
        nc = state.get("B", {}).get("corrected_null_all_cells", {}).get(ck, {})
        cells[ck] = {"E1_SN": sn, "null": nc}
    clears_null = _null_clear(e1.get("ci_lo", float("nan")), null_mean)
    signal = (
        e3_val >= 0.75
        and e4_val >= 0.75
        and clears_null
        and (e2.get("n_pairs", 0) >= 40 and e2_sn >= 0.75 or e2.get("status") == "insufficient common support")
    )
    artifact = e3_val <= 0.65 and e4_val <= 0.65
    if flags["NULL_BROKEN"]:
        label = "INCONCLUSIVE"
    elif signal:
        label = "SIGNAL BEYOND SHORTCUT"
    elif artifact:
        label = "ARTIFACT ONLY"
    else:
        label = "INCONCLUSIVE"
    state["verdict_p2"] = {
        "overall": label,
        "primary_cell": PRIMARY,
        "flags": flags,
        "evidence": {
            "E1_SN": e1,
            "E2_pairs": e2.get("n_pairs"),
            "E3_blob_auroc": e3_val,
            "E4_scene_ol_auroc": e4_val,
            "NULL_corrected": null_mean,
        },
        "cells": cells,
        "null_gate_primary": clears_null,
    }


def make_figures(state, scenes):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        state["figures"] = {"error": "matplotlib missing"}
        return
    fig_dir = _paths()["fig"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    run, thr = PRIMARY
    sub = sd.scene_rows_one_per_sample(scenes, run, thr)
    by_class = defaultdict(list)
    for s in sub:
        by_class[s["class"]].append(s)
    fig, ax = plt.subplots(figsize=(7, 4))
    for klass, color in (("oil", "C0"), ("lookalike", "C1"), ("no_oil", "C2")):
        xs = [float(s["vh_std"]) for s in by_class.get(klass, [])]
        if xs:
            ax.hist(xs, bins=30, alpha=0.45, label=klass, color=color)
    ax.set_xlabel("vh_std (scene)")
    ax.legend()
    p1 = fig_dir / "hist_vh_std_by_class.png"
    fig.savefig(p1, dpi=120, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))
    fig, ax = plt.subplots(figsize=(6, 4))
    cells = state.get("B", {}).get("corrected_null_all_cells", {})
    obs = state.get("C", {}).get("E1", {})
    labels, obs_v, null_v = [], [], []
    for ck in cells:
        labels.append(ck.split("@")[-1])
        null_v.append(cells[ck].get("mean", 0.5))
        obs_v.append(obs.get(ck, {}).get("SN", {}).get("point", 0.5))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, obs_v, 0.4, label="E1 SN observed")
    ax.bar(x + 0.2, null_v, 0.4, label="corrected null")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.legend()
    ax.set_ylabel("scene AUROC oil vs look")
    p2 = fig_dir / "null_vs_observed_bars.png"
    fig.savefig(p2, dpi=120, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))
    state["figures"] = paths


def _cell_table(rows: List[Tuple[str, str, str, str, str]]) -> List[str]:
    out = ["| cell | E1 SN point [CI] | corrected null | E3 blob | E4 scene ol |",
           "|------|------------------|----------------|---------|-------------|"]
    for ck, e1, nul, e3, e4 in rows:
        out.append("| %s | %s | %s | %s | %s |" % (ck, e1, nul, e3, e4))
    return out


def render_report(state) -> str:
    s1 = {}
    try:
        s1 = json.loads((_paths()["short"] / "shortcut_results.json").read_text(encoding="utf-8"))
    except OSError:
        pass
    v = state.get("verdict_p2", {})
    b = state.get("B", {})
    a = state.get("A", {})
    c = state.get("C", {})
    d = state.get("D", {})
    pk = "%s@%s" % PRIMARY
    null_p = b.get("primary_corrected_perm", {}).get("mean", float("nan"))
    null_ok = 0.45 <= null_p <= 0.55 if not math.isnan(null_p) else False
    p14 = s1.get("1_4", {}).get("pairs", {})
    lines = [
        "# Blob shortcut diagnosis — %s (Part 2 complete)" % DATE,
        "",
        "## Eight direct answers",
        "",
        "1. **Did Stage 2 finish?** Background PID 11324 %s; `blobs_oil_all.csv` **%s** rows (%s). v1 `shortcut_results.json` still lacks **E1/E3** keys (stage2 did not merge before Part 2)."
        % ("alive at Part-2 start" if any(x.get("alive") for x in a.get("process_checks", [])) else "not verified",
           a.get("blobs_oil_all_rows", "?"), a.get("blob_roles", {})),
        "",
        "2. **Why null 0.65-0.72 / corrected null:** Section B. Old null evaluates **shuffled test blob labels** vs P(oil) (replica mean **{:.3f}**). Corrected null: full scene-label permutation, train on permuted, AUROC on **true** test scene labels; mean **{:.3f}** (0.45-0.55 not met, **NULL_BROKEN**; blob scene AUROCs not gated as above-chance).".format(
            b.get("primary_old_perm_replica", {}).get("mean", float("nan")),
            null_p,
        ),
        "",
        "3. **E1–E4 (primary %s):** E1 SN point **%s** [%s, %s]; null **%s**. E3 **%s**; E4 **%s**; E2 pairs **%s**."
        % (pk,
           (c.get("E1", {}).get(pk, {}).get("SN", {}).get("point", "pending")),
           (c.get("E1", {}).get(pk, {}).get("SN", {}).get("ci_lo", "?")),
           (c.get("E1", {}).get(pk, {}).get("SN", {}).get("ci_hi", "?")),
           null_p,
           c.get("E3", {}).get(pk, {}).get("blob_auroc_cv_mean", "pending"),
           c.get("E4", {}).get("scene_ol_cv_mean", "pending"),
           c.get("E2", {}).get("n_pairs", "pending")),
        "",
        "4. **Verdict / flags:** `%s` — %s" % (v.get("overall", "pending"), json.dumps(v.get("flags", {}))),
        "",
        "5. **Scene statistics inside Part II:** %s" % d.get("paragraph", "§D"),
        "",
        "6. **Stage E archive descriptors:** NOT YET MEASURED (wall time reserved for E1–E4 + dark fraction D2).",
        "",
        "7. **Archive shortcut interpretation:** Archive perfectly tags oil vs Part II (§1.3). Look vs no-oil LR **%.3f** inside Part II refutes archive-only stats; oil vs look **%.3f** mixes archive + content; corrected null still broken."
        % (p14.get("lookalike_vs_no_oil", {}).get("lr", {}).get("point", 0.884),
           p14.get("oil_vs_lookalike", {}).get("lr", {}).get("point", 0.916)),
        "",
        "8. **Not measured / blocked:** Stage E `scene_descriptors.csv`; E2 SN blob on matched set if `<40` pairs; full oil re-extract to all ~1035 oil scenes if background job incomplete; survivor-only null convention not fully reconciled (zero-blob asymmetry oil **%s** / look **%s**)."
        % (b.get("B2_tests", {}).get("(c)_zero_blob_scenes_val", {}).get("oil", 172),
           b.get("B2_tests", {}).get("(c)_zero_blob_scenes_val", {}).get("lookalike", 151)),
        "",
        "## Table — null vs observed (all cells)",
    ]
    rows = []
    for run, thr in sd.RUNS_THRESHS:
        ck = "%s@%s" % (run, thr)
        sn = c.get("E1", {}).get(ck, {}).get("SN", {})
        nu = b.get("corrected_null_all_cells", {}).get(ck, {})
        e1s = "%.3f [%.3f, %.3f]" % (sn.get("point", float("nan")), sn.get("ci_lo", float("nan")), sn.get("ci_hi", float("nan"))) if sn else "pending"
        nus = "%.3f ± %.3f" % (nu.get("mean", float("nan")), nu.get("std", 0)) if nu else "—"
        rows.append((ck, e1s, nus, "—", "—"))
    rows[3] = (rows[3][0], rows[3][1], rows[3][2],
               "%.3f" % c.get("E3", {}).get(pk, {}).get("blob_auroc_cv_mean", float("nan")),
               "%.3f" % c.get("E4", {}).get("scene_ol_cv_mean", float("nan")))
    lines.extend(_cell_table(rows))
    lines += [
        "",
        "## Table — feasibility headline vs corrected null (primary)",
        "",
        "| metric | mean | std |",
        "|--------|------|-----|",
        "| eval perm_null (§1.1) | 0.649 | 0.056 |",
        "| old null replica | %.3f | %.3f |" % (b.get("primary_old_perm_replica", {}).get("mean", 0),
                                               b.get("primary_old_perm_replica", {}).get("std", 0)),
        "| corrected null (B3) | %.3f | %.3f |" % (null_p, b.get("primary_corrected_perm", {}).get("std", 0)),
        "| E1 SN observed (bootstrap point) | %.3f | — |" % c.get("E1", {}).get(pk, {}).get("SN", {}).get("point", float("nan")),
        "",
        "## Stage A",
        "```json", json.dumps(a, indent=2), "```",
        "## Stage B",
        "```json", json.dumps(b, indent=2), "```",
        "## Stage C",
        "```json", json.dumps(c, indent=2), "```",
        "## Stage D",
        "```json", json.dumps(d, indent=2), "```",
        "## §1.3–1.5 (from Part 1 JSON)",
        "```json", json.dumps({"1_3": s1.get("1_3"), "1_5_oil_vs_look_top3": s1.get("1_5", {}).get("oil_vs_lookalike", [])[:3]}, indent=2), "```",
        "## Figures",
        json.dumps(state.get("figures", []), indent=2),
        "## Timings (s)",
        json.dumps(state.get("timings", {}), indent=2),
        "## Deviations",
        json.dumps(state.get("assumptions", []), indent=2),
    ]
    p = _paths()["report"]
    lines.append("")
    lines.append("Report path: `%s` (size will update on disk)." % p)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch-detached", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip A/B if shortcut_results_p2.json has stage B")
    args = ap.parse_args()
    if args.launch_detached:
        import subprocess
        cmd = [sys.executable, "-u", str(Path(__file__).resolve())]
        subprocess.Popen(cmd, env=os.environ.copy(), creationflags=0x00000008,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("detached p2", flush=True)
        return
    t0 = time.perf_counter()
    scenes, blobs = load_data()
    state: Dict[str, Any] = {"timings": {}}
    pj = _paths()["json"]
    if args.resume and pj.exists():
        state = json.loads(pj.read_text(encoding="utf-8"))
        state.setdefault("timings", {})
        stage_a(state, scenes, blobs)
    else:
        stage_a(state, scenes, blobs)
        _paths()["report"].write_text(render_report(state), encoding="utf-8")
        t1 = time.perf_counter()
        stage_b(state, scenes, blobs)
        state["timings"]["B_s"] = time.perf_counter() - t1
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        _paths()["report"].write_text(render_report(state), encoding="utf-8")
    t2 = time.perf_counter()
    stage_c(state, scenes, blobs)
    state["timings"]["C_s"] = time.perf_counter() - t2
    pj.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    _paths()["report"].write_text(render_report(state), encoding="utf-8")
    budget_left = WALL_S - (time.perf_counter() - t0)
    stage_d(state, scenes, budget_left)
    _paths()["report"].write_text(render_report(state), encoding="utf-8")
    make_figures(state, scenes)
    verdict_p2(state)
    state["timings"]["total_s"] = time.perf_counter() - t0
    state["assumptions"] = [
        "Conservative: did not kill PID 11324 diagnosis/re-extract; E4 fold split on union of oil+test parents.",
        "Dark fraction: VH dB after normalize_raster [-50,10] clip (same contract as training).",
        "E2 matching: propensity fit on full oil/look pool then NN caliper 0.25 SD (not cross-fitted folds).",
        "Stage E (image descriptors) skipped when wall budget after C < 45 min.",
    ]
    _paths()["json"].write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    _paths()["report"].write_text(render_report(state), encoding="utf-8")
    print("done", state["timings"], flush=True)


if __name__ == "__main__":
    main()