"""
Summarise the outputs of scripts/real_s1_round1_analysis.py into one JSON
(reports/real_s1_round1/summary.json). Pure post-processing of measured data:
every number below is derived from the crops CSV / VAL JSON / probe JSON;
metric formulas come from ml/evaluation/metrics.py.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.metrics import (expected_calibration_error,  # noqa: E402
                                   object_metrics_from_counts,
                                   pixel_metrics_from_counts, scene_score_auc)

OUT = ROOT / "reports" / "real_s1_round1"
EXP = sys.argv[1] if len(sys.argv) > 1 else "full_20261105_slow_seed42"
N_PIX = 256 * 256


def r(x, n=4):
    return None if x is None else round(float(x), n)


# --------------------------------------------------------------------------- #
def crops_summary():
    rows = list(csv.DictReader(open(OUT / ("crops_%s.csv" % EXP), encoding="utf-8")))
    cfg = __import__("yaml").safe_load((ROOT / "experiments/real_s1" / EXP / "config.yaml").read_text())
    w = float(cfg["pos_weight"])
    n = len(rows)
    pos = np.array([int(x["mask_pos"]) for x in rows])
    pre = np.array([int(x["pre_aug_pos"]) for x in rows])
    klass = np.array([x["klass"] for x in rows])
    drawn = np.array([x["drawn"] for x in rows])
    empty = pos == 0
    out = {"n_crops": n, "batch_size": int(cfg["batch_size"]), "pos_weight_used": r(w, 3),
           "empty_fraction": r(empty.mean()),
           "prevalence_after_sampler_and_aug": r(pos.sum() / (n * N_PIX), 5),
           "prevalence_before_aug": r(pre.sum() / (n * N_PIX), 5),
           "augmentation_preserves_positive_count": bool((pre == pos).all()),
           "by_class": {}, "by_draw": {},
           "load_s_per_crop_median": r(np.median([float(x["load_s"]) for x in rows]), 4)}
    pi = pos.sum() / (n * N_PIX)
    out["implied_neg_over_pos_after_sampler"] = r((1 - pi) / pi, 2)
    # trainer-measured sampled prevalence for every epoch of the actual run
    hist = list(csv.DictReader(open(ROOT / "experiments/real_s1" / EXP / "history.csv", encoding="utf-8")))
    hp = np.array([float(h["positive_fraction"]) for h in hist])
    out["run_history_positive_fraction"] = {"mean": r(hp.mean(), 5), "min": r(hp.min(), 5),
                                            "max": r(hp.max(), 5), "epochs": len(hp)}
    for k in sorted(set(klass)):
        m = klass == k
        out["by_class"][k] = {"crops": int(m.sum()), "empty_fraction": r(empty[m].mean()),
                              "prevalence": r(pos[m].sum() / (m.sum() * N_PIX), 5)}
    for k in sorted(set(drawn)):
        m = drawn == k
        out["by_draw"][k] = {"crops": int(m.sum()), "empty_fraction": r(empty[m].mean()),
                             "prevalence": r(pos[m].sum() / (m.sum() * N_PIX), 5)}
    batches = np.array([int(x["batch"]) for x in rows])
    for ck in ("best", "last"):
        if ck + "_dice" not in rows[0]:
            continue
        S = np.array([float(x[ck + "_S"]) for x in rows])
        I = np.array([float(x[ck + "_I"]) for x in rows])
        bw = np.array([float(x[ck + "_bce_w"]) for x in rows])
        bu = np.array([float(x[ck + "_bce_u"]) for x in rows])
        d = np.array([float(x[ck + "_dice"]) for x in rows])
        gb = np.array([float(x[ck + "_gnorm_bce"]) for x in rows])
        gd = np.array([float(x[ck + "_gnorm_dice"]) for x in rows])
        fp05 = np.array([int(x[ck + "_fp05"]) for x in rows])
        total = bw + d  # per-sample; batch loss = mean over its samples (equal sizes)
        P = (bw - bu) / (w - 1.0)  # unweighted positive-pixel BCE (per-pixel mean)
        c = {"total_loss_mean": r(total.mean()), "bce_weighted_mean": r(bw.mean()),
             "dice_term_mean": r(d.mean()),
             "dice_term_from_empty_crops": r(d[empty].sum() / n),
             "dice_term_from_positive_crops": r(d[~empty].sum() / n),
             "share_of_total_from_empty_dice": r(d[empty].sum() / total.sum()),
             "empty_crop_dice": {"mean": r(d[empty].mean(), 6), "min": r(d[empty].min(), 6),
                                 "frac_ge_0.9999": r((d[empty] >= 0.9999).mean())},
             "empty_crop_S_sum_probs": {q: r(np.quantile(S[empty], qq), 2) for q, qq in
                                        (("p01", 0.01), ("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
             "empty_crop_dice_grad_bound_max": r((1e-6 / (S[empty] + 1e-6) ** 2).max(), 20),
             "grad_norm_wrt_logits": {
                 "empty_dice_median": r(np.median(gd[empty]), 20),
                 "empty_bce_median": r(np.median(gb[empty]), 8),
                 "positive_dice_median": r(np.median(gd[~empty]), 8),
                 "positive_bce_median": r(np.median(gb[~empty]), 8)},
             "positive_crop_dice_mean": r(d[~empty].mean()),
             "weighted_bce_mass_share_positive_pixels": r((w * P).sum() / bw.sum()),
             "fp_pixels_at_0.5_on_empty_crops_mean_frac": r(fp05[empty].mean() / N_PIX),
             "unweighted_bce_plus_dice_mean": r((bu + d).mean()),
             "alternatives": {}}
        # alternative Dice formulations on the SAME predictions
        def grouped(bs):
            gid = np.arange(n) // bs if bs != out["batch_size"] else batches
            return [np.nonzero(gid == g)[0] for g in np.unique(gid)]
        for bs in (out["batch_size"], 8, 16):
            vals, degenerate = [], 0
            for idx in grouped(bs):
                gsum = pos[idx].sum()
                degenerate += int(gsum == 0)
                vals.append(1.0 - (2 * I[idx].sum() + 1e-6) / (S[idx].sum() + gsum + 1e-6))
            c["alternatives"]["batch_dice_B%d" % bs] = {
                "mean": r(np.mean(vals)), "batches_all_empty_frac": r(degenerate / len(vals))}
        po_vals = []
        for idx in grouped(out["batch_size"]):
            m = pos[idx] > 0
            po_vals.append(d[idx][m].mean() if m.any() else 0.0)
        c["alternatives"]["positive_only_dice"] = {"mean_per_batch": r(np.mean(po_vals)),
                                                   "mean_over_positive_crops": r(d[~empty].mean())}
        c["alternatives"]["explicit_empty_softfp"] = {
            "mean": r(np.where(empty, S / N_PIX, d).mean()),
            "empty_crop_term_mean": r((S[empty] / N_PIX).mean())}
        out[ck] = c
    return out


# --------------------------------------------------------------------------- #
def val_summary():
    d = json.loads((OUT / ("val_full_%s.json" % EXP)).read_text(encoding="utf-8"))
    met = json.loads((ROOT / "experiments/real_s1" / EXP / "metrics.json").read_text(encoding="utf-8"))
    sc = [s for s in d["scenes"] if "counts" in s]
    ths = [str(t) for t in d["thresholds"]]

    def agg(scenes, th):
        c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for s in scenes:
            for k in c:
                c[k] += s["counts"][th][k]
        return c

    def pix(scenes, th):
        c = agg(scenes, th)
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        return {k: (r(v) if isinstance(v, float) else v) for k, v in m.items()}

    sets = {"all386": sc, "subset48": [s for s in sc if s["in_subset48"]]}
    out = {"n_scenes": len(sc), "checkpoint_epoch": d["checkpoint_epoch"], "thermal": d["thermal"],
           "subset48_matches_recorded": d["subset48_matches_recorded"], "sets": {}}
    rec = met["best"]["global"]
    sub65 = agg(sets["subset48"], "0.65")
    out["reproduces_trainer_subset48_at_0.65"] = {
        "trainer": {k: rec[k + "_pixels"] for k in ("tp", "fp", "fn")},
        "recomputed": {k: sub65[k] for k in ("tp", "fp", "fn")}}
    for name, S in sets.items():
        oil = [s for s in S if s["klass"] == "oil"]
        oil_pos = [s for s in oil if s["gt_pixels"] > 0]
        neg = {k: [s for s in S if s["klass"] == k] for k in ("no_oil", "lookalike")}
        o = {"scenes": {"total": len(S), "oil": len(oil), "oil_with_gt": len(oil_pos),
                        "no_oil": len(neg["no_oil"]), "lookalike": len(neg["lookalike"])},
             "gt_positive_fraction": r(sum(s["gt_pixels"] for s in S) / sum(s["n_pixels"] for s in S), 5),
             "by_threshold": {}}
        for th in ths:
            g = pix(S, th)
            oo = pix(oil, th)
            fp_tot = max(g["fp_pixels"], 1)
            row = {"global": {k: g[k] for k in ("precision", "recall", "dice", "iou", "fp_pixels", "tp_pixels", "fn_pixels")},
                   "oil_scenes": {k: oo[k] for k in ("precision", "recall", "dice", "iou")}}
            for k, ss in neg.items():
                c = agg(ss, th)
                row[k + "_pixel_fpr"] = r(c["fp"] / max(c["fp"] + c["tn"], 1), 5)
                row[k + "_share_of_fp"] = r(c["fp"] / fp_tot)
            o["by_threshold"][th] = row
        # precision-constrained operating points
        for scope in ("global", "oil_scenes"):
            ok = [(float(t), o["by_threshold"][t][scope]) for t in ths
                  if o["by_threshold"][t][scope]["precision"] >= 0.7]
            best = max(ok, key=lambda x: x[1]["recall"]) if ok else None
            o["best_recall_at_precision_ge_0.7_" + scope] = (
                {"threshold": best[0], **best[1]} if best else "NO THRESHOLD REACHES PRECISION 0.7")
        # object-level and image-level
        objs = {}
        for key in S[0]["objects"]:
            tot = {k: sum(s["objects"][key][k] for s in S) for k in ("gt_objects", "gt_detected", "pred_objects", "pred_matched")}
            om = object_metrics_from_counts(**tot)
            img = {}
            for k in ("no_oil", "lookalike"):
                ss = neg[k]
                img[k + "_scenes_flagged_frac"] = r(np.mean([s["objects"][key]["pred_positive_pixels"] > 0 for s in ss]))
            img["oil_with_gt_scenes_flagged_frac"] = r(np.mean([s["objects"][key]["pred_positive_pixels"] > 0 for s in oil_pos]))
            objs[key] = {**{k: r(v) for k, v in om.items()}, **img}
        o["objects_threshold@minarea"] = objs
        # calibration (VAL, all classes pooled) is only computed for all386 below
        out["sets"][name] = o

    # calibration
    cal = {}
    pooled = None
    for k, b in d["calibration"].items():
        b = {kk: np.array(v) for kk, v in b.items()}
        cal[k] = {"ece": r(expected_calibration_error(b), 5)}
        pooled = b if pooled is None else {kk: pooled[kk] + b[kk] for kk in b}
    cal["pooled"] = {"ece": r(expected_calibration_error(pooled), 5)}
    cal["pooled_bins"] = [{"bin": "%.2f-%.2f" % (i / 20, (i + 1) / 20), "pixels": int(pooled["count"][i]),
                           "mean_pred": r(pooled["sum_prob"][i] / pooled["count"][i]) if pooled["count"][i] else None,
                           "observed_oil_freq": r(pooled["sum_true"][i] / pooled["count"][i], 5) if pooled["count"][i] else None}
                          for i in range(20)]
    out["calibration_all386"] = cal

    # gate upper bound + proxy gate (all 386)
    S = sets["all386"]
    gates = {}
    for th in ("0.5", "0.65", "0.8"):
        oil_pos = [s for s in S if s["klass"] == "oil" and s["gt_pixels"] > 0]
        oil_all = [s for s in S if s["klass"] == "oil"]
        nonoil = [s for s in S if s["klass"] != "oil"]
        TP = sum(s["counts"][th]["tp"] for s in oil_all)
        FN = sum(s["counts"][th]["fn"] for s in oil_all)
        FPo = sum(s["counts"][th]["fp"] for s in oil_all)
        FPn = sum(s["counts"][th]["fp"] for s in nonoil)
        GT = TP + FN
        g = {"no_gate": {"precision": r(TP / max(TP + FPo + FPn, 1)), "recall": r(TP / GT)},
             "perfect_gate": {"precision": r(TP / max(TP + FPo, 1)), "recall": r(TP / GT)},
             "max_pass_rate_nonoil_for_precision_0.7_uniform_fp": r(max(0.0, (TP / 0.7 - TP - FPo) / max(FPn, 1)))}
        tps = sorted([s["counts"][th]["tp"] for s in oil_pos])
        gtp = sorted([s["gt_pixels"] for s in oil_pos])
        miss = {}
        for m in (0.05, 0.1, 0.2):
            k = int(round(m * len(oil_pos)))
            miss[str(m)] = {"recall_expected_random_miss": r((1 - m) * TP / GT),
                            "recall_worst_case_drop_largest_tp": r((TP - sum(tps[-k:] if k else [])) / GT),
                            "recall_if_gate_drops_smallest_slicks": r(
                                (TP - sum(s["counts"][th]["tp"] for s in sorted(oil_pos, key=lambda s: s["gt_pixels"])[:k])) / GT)}
        g["gate_misses_oil_scenes"] = miss
        fps = sorted([s["counts"][th]["fp"] for s in nonoil], reverse=True)
        g["nonoil_fp_concentration"] = {"top10pct_scenes_share": r(sum(fps[: max(1, len(fps) // 10)]) / max(sum(fps), 1)),
                                        "scenes_with_any_fp_frac": r(np.mean([f > 0 for f in fps]))}
        # proxy gate: scene score = p999 of the segmentation output (in-sample on VAL => optimistic)
        lab = np.array([1 if (s["klass"] == "oil" and s["gt_pixels"] > 0) else 0 for s in S])
        score = np.array([s["p999"] for s in S])
        proxy = {"scene_auc_p999": r(scene_score_auc(lab, score)),
                 "scene_auc_max_prob": r(scene_score_auc(lab, np.array([s["max_prob"] for s in S])))}
        for m in (0.05, 0.1):
            pos_scores = np.sort(score[lab == 1])
            cut = pos_scores[int(np.floor(m * len(pos_scores)))]
            keep = score >= cut
            tp = sum(s["counts"][th]["tp"] for s, k in zip(S, keep) if k)
            fp = sum(s["counts"][th]["fp"] for s, k in zip(S, keep) if k)
            proxy["target_miss_%s" % m] = {
                "oil_scene_miss_rate": r(1 - keep[lab == 1].mean()),
                "nonoil_pass_rate": r(keep[np.array([s["klass"] != "oil" for s in S])].mean()),
                "precision": r(tp / max(tp + fp, 1)), "recall": r(tp / GT)}
        g["proxy_gate_p999_in_sample"] = proxy
        gates[th] = g
    out["gate_analysis_all386"] = gates
    return out


def probe_summary():
    p = OUT / "probe_batch_thermal.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {"pause_c": d["pause_c"], "resume_c": d["resume_c"], "abort_c": d["abort_c"],
            "results": d["results"]}


def main():
    out = {"experiment": EXP}
    for name, fn in (("crops", crops_summary), ("val", val_summary), ("probe", probe_summary)):
        try:
            out[name] = fn()
        except FileNotFoundError as exc:
            out[name] = "NOT YET MEASURED (%s)" % exc.filename
    path = OUT / "summary.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
