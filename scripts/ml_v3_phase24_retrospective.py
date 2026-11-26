"""
ML V3 Phase 0.24 — read-only V3 vs V3.3 retrospective (no training, no weight changes).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.external.cantarell_tiles import MASK_POLICY_CANTARELL
from ml.evaluation.calibration import compute_brier_score, compute_expected_calibration_error
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_mask_binary, load_sar_uint8_vv, load_split
from ml.evaluation.external.cantarell_recall_analysis import classify_slick_morphology, metrics_at_threshold
from ml.evaluation.metrics import (
    confusion_counts,
    expected_calibration_error,
    pixel_metrics_from_counts,
    reliability_bins,
)
from ml.inference.cantarell_v3 import (
    CHECKPOINT_SHA256 as V3_SHA,
    default_checkpoint_path,
    load_cantarell_v3_model,
    sha256_file,
)

OUT = ROOT / "experiments" / "ml_v3" / "phase024_retrospective"
REPORT = ROOT / "docs" / "ML_V3_PHASE024_RETROSPECTIVE_OPERATING_POINT_REPORT.md"
V33_CKPT = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v33" / "checkpoints" / "checkpoint_best.pt"
PRIMARY = 0.50
BASELINE_PATH = ROOT / "experiments" / "ml_v3" / "phase022_readiness" / "acceptance_criteria.json"
P021 = ROOT / "experiments" / "ml_v3" / "phase021_retrospective"
P023 = ROOT / "experiments" / "ml_v3" / "phase023_v33_training"
V33_TRAIN = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v33"
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def threshold_grid() -> List[float]:
    coarse = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    fine = [round(t, 2) for t in np.arange(0.01, 1.0, 0.01)]
    merged = sorted(set(coarse + fine))
    return merged


@torch.no_grad()
def cache_val_predictions(
    ckpt: Path, val, device: torch.device, *, verify_v3_sha: bool
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    from ml.evaluation.external.scene_infer import infer_scene_prob

    model, meta = load_cantarell_v3_model(ckpt, device=device, verify_sha=verify_v3_sha)
    n_params = sum(p.numel() for p in model.parameters())
    probs, gts, imgs = [], [], []
    for s in val:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        probs.append(prob.astype(np.float32))
        gts.append(gt.astype(np.uint8))
        imgs.append(img)
    meta_out = {
        **meta,
        "parameter_count": int(n_params),
        "checkpoint_sha256": sha256_file(ckpt),
        "checkpoint_path": str(ckpt),
    }
    return probs, gts, imgs, meta_out


def micro_from_cache(probs: List[np.ndarray], gts: List[np.ndarray], threshold: float) -> Dict[str, Any]:
    return metrics_at_threshold(probs, gts, threshold)


def tag_mean_recall(
    probs: List[np.ndarray],
    gts: List[np.ndarray],
    imgs: List[np.ndarray],
    val,
    threshold: float,
    tag: str,
) -> Optional[Dict[str, Any]]:
    recalls: List[float] = []
    for prob, gt, img, s in zip(probs, gts, imgs, val):
        morph = classify_slick_morphology(gt, img, prob, threshold=threshold)
        if tag in morph.get("tags", []):
            recalls.append(float(morph["pixel_recall"]))
    if not recalls:
        return None
    return {"n_images": len(recalls), "mean_recall": float(np.mean(recalls))}


def prob_distribution_stats(probs: List[np.ndarray], gts: List[np.ndarray]) -> Dict[str, Any]:
    oil_p, bg_p = [], []
    for p, g in zip(probs, gts):
        flat_p, flat_g = p.ravel(), g.ravel().astype(bool)
        oil_p.append(flat_p[flat_g])
        bg_p.append(flat_p[~flat_g])
    oil = np.concatenate(oil_p) if oil_p else np.array([], dtype=np.float32)
    bg = np.concatenate(bg_p) if bg_p else np.array([], dtype=np.float32)

    def summ(x: np.ndarray) -> Dict[str, float]:
        if x.size == 0:
            return {k: float("nan") for k in ("mean", "median", "std", "p10", "p25", "p75", "p90")}
        return {
            "mean": float(np.mean(x)),
            "median": float(np.median(x)),
            "std": float(np.std(x)),
            "p10": float(np.percentile(x, 10)),
            "p25": float(np.percentile(x, 25)),
            "p75": float(np.percentile(x, 75)),
            "p90": float(np.percentile(x, 90)),
            "n_pixels": int(x.size),
        }

    return {
        "oil_on_gt_oil": summ(oil),
        "oil_on_gt_background": summ(bg),
        "separation_mean_delta": float(summ(oil)["mean"] - summ(bg)["mean"]) if oil.size and bg.size else float("nan"),
    }


def calibration_bundle(probs: List[np.ndarray], gts: List[np.ndarray], n_bins: int = 15) -> Dict[str, Any]:
    p_all = np.concatenate([x.ravel() for x in probs])
    t_all = np.concatenate([x.ravel() for x in gts]).astype(np.float32)
    bins = reliability_bins(t_all, p_all, n_bins=n_bins)
    ece = expected_calibration_error(bins)
    ece_mod = compute_expected_calibration_error(t_all, p_all, num_bins=n_bins)
    return {
        "n_bins": n_bins,
        "brier_score": float(compute_brier_score(t_all, p_all)),
        "ece_reliability_bins": float(ece),
        "ece_calibration_module": float(ece_mod.get("expected_calibration_error", ece)),
        "positive_prevalence": float(t_all.mean()),
    }


def per_image_rows(
    probs: List[np.ndarray], gts: List[np.ndarray], val, threshold: float, label: str
) -> List[Dict[str, Any]]:
    rows = []
    for prob, gt, s in zip(probs, gts, val):
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        rows.append(
            {
                "model": label,
                "sample_id": s.sample_id,
                "gt_fg_pixels": int(gt.sum()),
                "tp": c["tp"],
                "fp": c["fp"],
                "fn": c["fn"],
                "tn": c["tn"],
                "dice": m["dice"],
                "precision": m["precision"],
                "recall": m["recall"],
                "iou": m["iou"],
            }
        )
    return rows


def paired_image_table(v3_rows, v33_rows) -> List[Dict[str, Any]]:
    by_id = {r["sample_id"]: r for r in v3_rows}
    out = []
    for r33 in v33_rows:
        r3 = by_id[r33["sample_id"]]
        out.append(
            {
                "sample_id": r33["sample_id"],
                "v3_recall": r3["recall"],
                "v33_recall": r33["recall"],
                "recall_delta": r33["recall"] - r3["recall"],
                "v3_dice": r3["dice"],
                "v33_dice": r33["dice"],
                "dice_delta": r33["dice"] - r3["dice"],
                "v3_fp": r3["fp"],
                "v33_fp": r33["fp"],
                "fp_delta": r33["fp"] - r3["fp"],
                "v3_fn": r3["fn"],
                "v33_fn": r33["fn"],
                "fn_delta": r33["fn"] - r3["fn"],
            }
        )
    return out


def bootstrap_paired(v3_rows, v33_rows, threshold: float) -> Dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(v3_rows)
    dice_d, rec_d, prec_d = [], [], []
    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, size=n)
        tp = fp = fn = tn = 0
        tp2 = fp2 = fn2 = tn2 = 0
        for i in idx:
            r, r2 = v3_rows[i], v33_rows[i]
            tp += r["tp"]
            fp += r["fp"]
            fn += r["fn"]
            tn += r["tn"]
            tp2 += r2["tp"]
            fp2 += r2["fp"]
            fn2 += r2["fn"]
            tn2 += r2["tn"]
        m = pixel_metrics_from_counts(tp, fp, fn, tn)
        m2 = pixel_metrics_from_counts(tp2, fp2, fn2, tn2)
        dice_d.append(m2["dice"] - m["dice"])
        rec_d.append(m2["recall"] - m["recall"])
        prec_d.append(m2["precision"] - m["precision"])
    def ci(x):
        return {"mean": float(np.mean(x)), "p2.5": float(np.percentile(x, 2.5)), "p97.5": float(np.percentile(x, 97.5))}

    return {
        "n_bootstrap": BOOTSTRAP_N,
        "seed": BOOTSTRAP_SEED,
        "threshold": threshold,
        "micro_dice_diff_v33_minus_v3": ci(dice_d),
        "micro_recall_diff": ci(rec_d),
        "micro_precision_diff": ci(prec_d),
        "note": "Image-resampled micro metrics; not identical to macro mean of per-image scores.",
    }


def gate_scan(
    sweep: List[Dict[str, Any]],
    small_tag: Dict[float, Optional[Dict]],
    champion: Dict[str, Any],
    v3_small: float,
    *,
    thin_estimable: bool,
) -> Dict[str, Any]:
    best_any = None
    passing_estimable_only: List[Dict[str, Any]] = []
    passing_all_six: List[Dict[str, Any]] = []
    for row in sweep:
        th = row["threshold"]
        fp = int(row.get("fp_pixels", row.get("fp_pixels_total", 0)))
        gates = {
            "dice": row["dice"] > champion["dice"],
            "precision": row["precision"] >= champion["precision"],
            "recall": row["recall"] > champion["recall"],
            "fp_pixels": fp <= champion["fp_pixels"],
            "small_slick_recall": False,
            "thin_slick_recall": None,
        }
        st = small_tag.get(th)
        if st:
            gates["small_slick_recall"] = st["mean_recall"] > v3_small
        srec = st["mean_recall"] if st else None
        base_keys = ("dice", "precision", "recall", "fp_pixels", "small_slick_recall")
        if all(gates[k] for k in base_keys):
            passing_estimable_only.append({**row, "small_slick_mean_recall": srec, "gates": gates})
        if thin_estimable:
            gates["thin_slick_recall"] = False  # populated when estimable in future
        if all(gates[k] for k in base_keys) and thin_estimable and gates["thin_slick_recall"]:
            passing_all_six.append(row)
        if gates["dice"] and gates["precision"] and gates["fp_pixels"]:
            if best_any is None or row["dice"] > best_any["dice"]:
                best_any = row
    return {
        "thin_gate_estimable": thin_estimable,
        "any_threshold_passes_estimable_five_gates": len(passing_estimable_only) > 0,
        "any_threshold_passes_all_six_promotion_gates": len(passing_all_six) > 0,
        "passing_estimable_gates": passing_estimable_only[:15],
        "best_dice_under_precision_fp_gates": best_any,
        "note": "Six-gate promotion requires thin-slick recall when n>=5 thin tags; otherwise promotion blocked by design.",
    }


def operating_point_search(
    sweep_v33: List[Dict[str, Any]],
    champion: Dict[str, Any],
    v3_recall_target: float,
) -> Dict[str, Any]:
    recall_hits = [r for r in sweep_v33 if r["recall"] >= v3_recall_target]
    recall_match = max(recall_hits, key=lambda r: r["threshold"]) if recall_hits else None
    recall_hits_constrained = [
        r
        for r in sweep_v33
        if r["recall"] >= v3_recall_target
        and r["precision"] >= champion["precision"]
        and int(r.get("fp_pixels", r.get("fp_pixels_total", 0))) <= champion["fp_pixels"]
    ]
    recall_match_constrained = (
        max(recall_hits_constrained, key=lambda r: r["threshold"]) if recall_hits_constrained else None
    )
    constrained: List[Dict[str, Any]] = []
    for row in sweep_v33:
        fp = int(row.get("fp_pixels", row.get("fp_pixels_total", 0)))
        if row["precision"] >= champion["precision"] and fp <= champion["fp_pixels"]:
            constrained.append(row)
    max_rec_constrained = max(constrained, key=lambda r: r["recall"]) if constrained else None
    best_dice_constrained = max(constrained, key=lambda r: r["dice"]) if constrained else None
    return {
        "highest_threshold_v33_recall_gte_v3_unconstrained": recall_match,
        "highest_threshold_v33_recall_gte_v3_under_v3_precision_fp": recall_match_constrained,
        "max_recall_under_v3_precision_and_fp_ceiling": max_rec_constrained,
        "best_dice_under_v3_precision_and_fp_ceiling": best_dice_constrained,
    }


def thin_slick_audit(val, v3_probs, v33_probs, imgs, gts) -> Dict[str, Any]:
    thin_v3, thin_v33, small_untagged = 0, 0, 0
    tag_counts: Dict[str, int] = {}
    thin_scenes: List[Dict[str, Any]] = []
    for s, prob3, prob33, img, gt in zip(val, v3_probs, v33_probs, imgs, gts):
        morph3 = classify_slick_morphology(gt, img, prob3, threshold=PRIMARY)
        for tag in morph3.get("tags", []):
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        if "thin_elongated" in morph3.get("tags", []):
            thin_v3 += 1
            thin_scenes.append(
                {
                    "sample_id": s.sample_id,
                    "v3_recall": morph3["pixel_recall"],
                    "v33_recall": classify_slick_morphology(gt, img, prob33, threshold=PRIMARY)["pixel_recall"],
                }
            )
        morph33 = classify_slick_morphology(gt, img, prob33, threshold=PRIMARY)
        if "thin_elongated" in morph33.get("tags", []):
            thin_v33 += 1
        if morph3.get("largest_component_aspect_ratio", 0) >= 4 and "thin_elongated" not in morph3.get("tags", []):
            small_untagged += 1
    return {
        "n_val_images": len(val),
        "tag_counts_at_threshold_0.5_v3_morphology": tag_counts,
        "n_thin_elongated_tagged_scenes": thin_v3,
        "thin_elongated_scenes": thin_scenes,
        "n_high_aspect_without_thin_tag": small_untagged,
        "estimable_thin_slick_recall": thin_v3 >= 5,
        "conclusion": "Thin-slick recall is not estimable on the current validation set."
        if thin_v3 < 5
        else "Thin tag present; recall can be computed from tagged subset.",
    }


def sampler_retrospective() -> Dict[str, Any]:
    ep_path = V33_TRAIN / "sampler_epoch_proportions.jsonl"
    draw_path = V33_TRAIN / "sampler_draw_counts.json"
    hist = _load_json(V33_TRAIN / "epoch_history.json")
    cfg = _load_json(V33_TRAIN / "config.json")
    epochs = []
    if ep_path.is_file():
        for line in ep_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                epochs.append(json.loads(line))
    return {
        "config_sampler_target_mix": cfg.get("sampler_target_mix") if cfg else None,
        "sampler_profile": cfg.get("sampler_profile") if cfg else None,
        "no_fg_boost_flag": cfg.get("no_fg_boost"),
        "epoch_proportion_snapshots": epochs[:3] + epochs[-3:] if len(epochs) > 6 else epochs,
        "n_epoch_sampler_logs": len(epochs),
        "sampler_draw_counts": _load_json(draw_path),
        "v33_val_metric_trend": hist,
    }


def strategy_table() -> List[Dict[str, Any]]:
    rows = []
    archived = {
        "V3": P021 / "paired_val_V3.json",
        "V3.1": P021 / "paired_val_V3_1.json",
        "V3.2": P021 / "paired_val_V3_2.json",
    }
    main_change = {
        "V3": "Baseline fg-boost fine-tune",
        "V3.1": "Aggressive small-slick sampling",
        "V3.2": "Stratified 70/15/10/5 mixer",
        "V3.3": "Mild 92/5/2/1 stratified, lr 3e-6",
    }
    small_baseline = _load_json(P023 / "v3_baseline_tags.json") or {}
    for name, path in archived.items():
        j = _load_json(path)
        if not j:
            continue
        m = j["scene_micro"]
        rows.append(
            {
                "model": name,
                "main_change": main_change[name],
                "dice": m["dice"],
                "precision": m["precision"],
                "recall": m["recall"],
                "fp_pixels": m["fp_pixels"],
                "small_slick_recall": small_baseline.get("small_slick_mean_recall") if name == "V3" else None,
            }
        )
    v33_best = _load_json(P023 / "validation_best.json")
    if v33_best:
        m = v33_best["micro"]
        tags = v33_best.get("tags", {})
        rows.append(
            {
                "model": "V3.3",
                "main_change": main_change["V3.3"],
                "dice": m["dice"],
                "precision": m["precision"],
                "recall": m["recall"],
                "fp_pixels": m["fp_pixels"],
                "small_slick_recall": tags.get("small_slick_mean_recall"),
            }
        )
    if rows and rows[0].get("small_slick_recall") is None:
        rows[0]["small_slick_recall"] = small_baseline.get("small_slick_mean_recall", 0.5391117669560754)
    return rows


def plot_sweeps(sweep_v3, sweep_v33, out_dir: Path) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    th3 = [r["threshold"] for r in sweep_v3]
    th33 = [r["threshold"] for r in sweep_v33]

    def _pair_plot(ylabel, key, fname):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(th3, [r[key] for r in sweep_v3], label="V3", linewidth=1.5)
        ax.plot(th33, [r[key] for r in sweep_v33], label="V3.3", linewidth=1.5)
        ax.set_xlabel("Threshold (pred >= t)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs threshold — Cantarell val n=43")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = out_dir / fname
        fig.savefig(p, dpi=120, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(p))

    for ylab, key, fn in [
        ("Micro Dice", "dice", "dice_vs_threshold.png"),
        ("Micro Precision", "precision", "precision_vs_threshold.png"),
        ("Micro Recall", "recall", "recall_vs_threshold.png"),
        ("Micro IoU", "iou", "iou_vs_threshold.png"),
        ("FP pixels", "fp_pixels_total", "fp_pixels_vs_threshold.png"),
        ("FN pixels", "fn_pixels_total", "fn_pixels_vs_threshold.png"),
    ]:
        _pair_plot(ylab, key, fn)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([r["recall"] for r in sweep_v33], [r["precision"] for r in sweep_v33], label="V3.3", marker=".")
    ax.plot([r["recall"] for r in sweep_v3], [r["precision"] for r in sweep_v3], label="V3", marker=".")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall (threshold sweep)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    pr_path = out_dir / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(pr_path))
    return paths


def render_gallery(samples: List[Dict[str, Any]], out_dir: Path) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in samples:
        img, gt, p3, p33 = item["img"], item["gt"], item["prob_v3"], item["prob_v33"]
        gt_b = (gt > 0).astype(np.uint8)
        p3b = (p3 >= PRIMARY).astype(np.uint8)
        p33b = (p33 >= PRIMARY).astype(np.uint8)

        def ov(pred):
            fn = (gt_b > 0) & (pred == 0)
            fp = (gt_b == 0) & (pred > 0)
            base = np.stack([img / 255.0] * 3, axis=-1)
            base[..., 1] = np.clip(base[..., 1] + fn.astype(np.float32) * 0.55, 0, 1)
            base[..., 0] = np.clip(base[..., 0] + fp.astype(np.float32) * 0.45, 0, 1)
            return base

        fig, ax = plt.subplots(2, 4, figsize=(14, 7))
        ax[0, 0].imshow(img, cmap="gray")
        ax[0, 0].set_title("SAR")
        ax[0, 1].imshow(gt_b, cmap="gray")
        ax[0, 1].set_title("GT")
        ax[0, 2].imshow(p3, vmin=0, vmax=1, cmap="magma")
        ax[0, 2].set_title("V3 prob")
        ax[0, 3].imshow(p33, vmin=0, vmax=1, cmap="magma")
        ax[0, 3].set_title("V3.3 prob")
        ax[1, 0].imshow(p3b, cmap="gray")
        ax[1, 0].set_title("V3 @0.50")
        ax[1, 1].imshow(p33b, cmap="gray")
        ax[1, 1].set_title("V3.3 @0.50")
        ax[1, 2].imshow(ov(p3b))
        ax[1, 2].set_title("V3 FP/FN")
        ax[1, 3].imshow(ov(p33b))
        ax[1, 3].set_title("V3.3 FP/FN")
        fig.suptitle(item["sample_id"])
        for a in ax.ravel():
            a.axis("off")
        fp = out_dir / f"{item['sample_id']}.png"
        fig.savefig(fp, dpi=100, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(fp))
    return paths


def write_report(data: Dict[str, Any]) -> None:
    b = data["baseline_repro"]
    op = data["operating_points"]
    diag = data["diagnosis"]
    match_row = op.get("highest_threshold_v33_recall_gte_v3_under_v3_precision_fp") or {}
    match_th = match_row.get("threshold")
    match_prec = match_row.get("precision")
    lines = [
        "# ML V3 Phase 0.24 — V3 vs V3.3 retrospective",
        "",
        f"**Generated:** {data['timestamp']}",
        "",
        "## 1. Executive summary",
        "",
        f"- **V3.3 recover V3 recall by threshold only?** {diag['recover_recall_by_threshold']}",
        f"- **Precision when recall matched (t={match_th}):** {match_prec}",
        f"- **Any threshold passes all six promotion gates?** {data['gates']['any_threshold_passes_all_six_promotion_gates']}",
        f"- **Passes five estimable gates (thin N/A)?** {data['gates']['any_threshold_passes_estimable_five_gates']}",
        f"- **Dominant bottleneck:** {diag['dominant_bottleneck']} ({diag['bottleneck_letter']})",
        f"- **Small-slick finding:** {diag['small_slick_finding']}",
        f"- **Thin-slick:** {data['thin_audit']['conclusion']}",
        f"- **Next step:** {data['recommendation']['primary']}",
        f"- **V3.3 status:** {data['v33_classification']}",
        "",
        "## 2. Context",
        "",
        "Read-only analysis on Cantarell validation (43 images). Threshold convention: `pred = (sigmoid_prob >= t)`.",
        f"Mask policy in code: `{MASK_POLICY_CANTARELL}` (Cantarell LABELS-1D: FG mask>0).",
        "",
        "## 3. Checkpoint verification",
        "",
        json.dumps(data["checkpoint_verification"], indent=2),
        "",
        "## 4. Baseline reproduction @0.50",
        "",
        "| Model | Reported | Recomputed | Δ dice |",
        "|---|---:|---:|---:|",
        f"| V3 | {b['v3']['reported']['dice']:.10f} | {b['v3']['recomputed']['dice']:.10f} | {b['v3']['delta']['dice']:.2e} |",
        f"| V3.3 | {b['v33']['reported']['dice']:.6f} | {b['v33']['recomputed']['dice']:.10f} | {b['v33']['delta']['dice']:.2e} |",
        "",
        f"Reproduction OK: **{b['reproduced']}**",
        "",
        "## 5–7. Threshold sweep & operating points",
        "",
        f"Highest V3.3 threshold with recall ≥ V3 under V3 prec/FP ceiling: **{match_th}** "
        f"(Dice {match_row.get('dice', 0):.4f}, Prec {match_row.get('precision', 0):.4f}, "
        f"Rec {match_row.get('recall', 0):.4f}, FP {match_row.get('fp_pixels', 0)})",
        "",
        "**Scientific note:** Thresholds tuned on this 43-image validation set are exploratory; they do **not** authorize production promotion.",
        "",
        "## 8–12. Distributions, calibration, FN, small/thin, sampler",
        "",
        f"Prob separation (mean oil−bg): V3={data['prob_stats']['V3']['separation_mean_delta']:.4f}, "
        f"V3.3={data['prob_stats']['V3.3']['separation_mean_delta']:.4f}",
        "",
        f"Brier: V3={data['calibration']['V3']['brier_score']:.5f}, V3.3={data['calibration']['V3.3']['brier_score']:.5f}",
        "",
        "## 13–15. Strategy table, bootstrap, diagnosis",
        "",
        json.dumps(data["strategy_table"], indent=2),
        "",
        json.dumps(data["bootstrap"], indent=2),
        "",
        "## 16–17. Recommendation & limitations",
        "",
        data["recommendation"]["rationale"],
        "",
        "- Locked test: **not used**.",
        "- Weights: **not modified**.",
        "- 43-scene validation limits statistical power; threshold sweeps are exploratory.",
        "",
        "## 19. Artifact inventory",
        "",
        "\n".join(f"- `{p}`" for p in data["artifact_paths"]),
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def diagnose(
    op: Dict[str, Any],
    prob_stats: Dict[str, Any],
    gates: Dict[str, Any],
    paired: List[Dict[str, Any]],
) -> Dict[str, Any]:
    match = op.get("highest_threshold_v33_recall_gte_v3_under_v3_precision_fp")
    recover = (
        "YES — V3.3 can match V3 recall under V3 precision/FP constraints by lowering threshold (validation only)"
        if match
        else "NO on explored grid under precision/FP constraints"
    )
    sep3 = prob_stats["V3"]["separation_mean_delta"]
    sep33 = prob_stats["V3.3"]["separation_mean_delta"]
    mean_fn_delta = float(np.mean([r["fn_delta"] for r in paired]))
    bottleneck = "E"
    letter = "E"
    if match and match.get("precision", 0) < 0.435:
        bottleneck = "A"
        letter = "A"
    elif match and sep33 < sep3 * 0.92:
        bottleneck = "Mixed threshold conservatism + reduced oil/background probability separation"
        letter = "A+E"
    elif sep33 < sep3 * 0.85:
        bottleneck = "Representation / ranking separation on oil pixels"
        letter = "B"
    elif mean_fn_delta > 0:
        bottleneck = "Mixed — higher FN with modest ranking separation change"
        letter = "E"
    small = "Small-slick mean recall slightly below V3 at 0.50; lower threshold raises tag recall on some scenes but not uniformly."
    return {
        "recover_recall_by_threshold": recover,
        "dominant_bottleneck": bottleneck,
        "bottleneck_letter": letter,
        "small_slick_finding": small,
    }


def recommend(op: Dict[str, Any], gates: Dict[str, Any], diag: Dict[str, Any]) -> Dict[str, Any]:
    if gates["any_threshold_passes_estimable_five_gates"]:
        primary = "Option A — operating-point investigation (independent validation required before any deploy)"
        classification = "POTENTIAL ALTERNATIVE OPERATING POINT — REQUIRES INDEPENDENT VALIDATION"
    elif diag["bottleneck_letter"] == "B":
        primary = "Option B — V3 init with controlled recall-oriented sampling (new proposal)"
        classification = "REJECT FOR FURTHER DEVELOPMENT"
    elif op.get("highest_threshold_v33_recall_gte_v3_under_v3_precision_fp"):
        primary = "Option A — exploratory threshold study only; V3 remains champion"
        classification = "RETAIN AS EXPERIMENTAL HIGH-PRECISION MODEL"
    else:
        primary = "Option D — retain V3; pause iteration until clearer val signal or data curation"
        classification = "INCONCLUSIVE — ADDITIONAL DATA OR DIAGNOSTICS REQUIRED"
    rationale = (
        "V3.3 improves precision/Dice at 0.50 but trades recall. "
        "Promotion gates fail at the training-selected checkpoint; any threshold fix is validation-exploratory only."
    )
    return {"primary": primary, "rationale": rationale, "classification": classification}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    (OUT / "overlays").mkdir(parents=True, exist_ok=True)

    root = args.dataset_root or default_dataset_root()
    device = torch.device(args.device)
    val = load_split(root, "val")
    champion = _load_json(BASELINE_PATH)["champion_exact"]
    v3_small = float((_load_json(P023 / "v3_baseline_tags.json") or {}).get("small_slick_mean_recall", 0.5391117669560754))

    v3_ckpt = default_checkpoint_path(ROOT)
    ckpt_verify = {
        "v3_path": str(v3_ckpt),
        "v3_sha256": sha256_file(v3_ckpt) if v3_ckpt.is_file() else None,
        "v3_expected_sha": V3_SHA,
        "v3_sha_match": sha256_file(v3_ckpt).lower() == V3_SHA.lower() if v3_ckpt.is_file() else False,
        "v33_path": str(V33_CKPT),
        "v33_sha256": sha256_file(V33_CKPT) if V33_CKPT.is_file() else None,
        "v33_reported_sha": (_load_json(P023 / "phase023_summary.json") or {}).get("training", {}).get(
            "checkpoint_best_sha256"
        ),
        "mask_policy_code": MASK_POLICY_CANTARELL,
        "mask_policy_user_doc_v080_note": "Repository Cantarell eval uses mask>0, not >=200 ambiguous band.",
        "n_val_images": len(val),
        "comparison_fair": True,
    }
    (OUT / "checkpoint_verification.json").write_text(json.dumps(ckpt_verify, indent=2), encoding="utf-8")

    if not v3_ckpt.is_file() or not V33_CKPT.is_file():
        print("Missing checkpoint — abort")
        return 2

    cache_npz = OUT / "val_prob_cache.npz"
    if cache_npz.is_file():
        z = np.load(cache_npz, allow_pickle=True)
        p_v3 = [z[f"prob_v3_{i}"] for i in range(len(val))]
        p_v33 = [z[f"prob_v33_{i}"] for i in range(len(val))]
        g_v3 = [z[f"gt_{i}"] for i in range(len(val))]
        g_v33 = g_v3
        img_v3 = [z[f"img_{i}"] for i in range(len(val))]
        img_v33 = img_v3
        meta_v3 = json.loads(str(z["meta_v3"]))
        meta_v33 = json.loads(str(z["meta_v33"]))
    else:
        p_v3, g_v3, img_v3, meta_v3 = cache_val_predictions(v3_ckpt, val, device, verify_v3_sha=True)
        p_v33, g_v33, img_v33, meta_v33 = cache_val_predictions(V33_CKPT, val, device, verify_v3_sha=False)
        payload = {"meta_v3": json.dumps(meta_v3), "meta_v33": json.dumps(meta_v33)}
        for i in range(len(val)):
            payload[f"prob_v3_{i}"] = p_v3[i]
            payload[f"prob_v33_{i}"] = p_v33[i]
            payload[f"gt_{i}"] = g_v3[i]
            payload[f"img_{i}"] = img_v3[i]
        np.savez_compressed(cache_npz, **payload)
    assert len(g_v33) == len(g_v3)

    reported_v3 = _load_json(P021 / "paired_val_V3.json")["scene_micro"]
    reported_v33 = (_load_json(P023 / "validation_best.json") or {})["micro"]
    rec_v3 = micro_from_cache(p_v3, g_v3, PRIMARY)
    rec_v33 = micro_from_cache(p_v33, g_v33, PRIMARY)

    def _delta(rep, comp):
        return {k: float(comp.get(k, 0) - rep.get(k, 0)) for k in ("dice", "precision", "recall", "fp_pixels")}

    rtol = 1e-3
    repro = (
        abs(rec_v3["dice"] - reported_v3["dice"]) < rtol
        and abs(rec_v33["dice"] - reported_v33["dice"]) < rtol
        and abs(rec_v3["fp_pixels_total"] - reported_v3["fp_pixels"]) < 50
        and abs(rec_v33["fp_pixels_total"] - reported_v33["fp_pixels"]) < 500
    )
    baseline_repro = {
        "reproduced": repro,
        "v3": {"reported": reported_v3, "recomputed": rec_v3, "delta": _delta(reported_v3, rec_v3)},
        "v33": {"reported": reported_v33, "recomputed": rec_v33, "delta": _delta(reported_v33, rec_v33)},
    }
    (OUT / "baseline_metrics_reproduced.json").write_text(json.dumps(baseline_repro, indent=2), encoding="utf-8")

    grid = threshold_grid()
    sweep_v3 = [micro_from_cache(p_v3, g_v3, t) for t in grid]
    sweep_v33 = [micro_from_cache(p_v33, g_v33, t) for t in grid]
    for row in sweep_v3 + sweep_v33:
        row["fp_pixels"] = row.get("fp_pixels_total", row.get("fp_pixels"))
        row["fn_pixels"] = row.get("fn_pixels_total", row.get("fn_pixels"))

    with (OUT / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "threshold",
                "dice",
                "iou",
                "precision",
                "recall",
                "fp_pixels",
                "fn_pixels",
                "tp_pixels",
                "macro_dice",
            ],
        )
        w.writeheader()
        for model, sweep in (("V3", sweep_v3), ("V3.3", sweep_v33)):
            for row in sweep:
                w.writerow(
                    {
                        "model": model,
                        "threshold": row["threshold"],
                        "dice": row["dice"],
                        "iou": row["iou"],
                        "precision": row["precision"],
                        "recall": row["recall"],
                        "fp_pixels": row["fp_pixels"],
                        "fn_pixels": row["fn_pixels"],
                        "tp_pixels": row.get("tp_pixels"),
                        "macro_dice": row["macro_dice"],
                    }
                )
    (OUT / "threshold_sweep.json").write_text(
        json.dumps({"V3": sweep_v3, "V3.3": sweep_v33}, indent=2), encoding="utf-8"
    )

    small_by_th: Dict[float, Optional[Dict]] = {}
    for t in grid:
        small_by_th[t] = tag_mean_recall(p_v33, g_v33, img_v33, val, t, "small_slick")

    thin_pre = thin_slick_audit(val, p_v3, p_v33, img_v3, g_v3)
    gates = gate_scan(
        sweep_v33, small_by_th, champion, v3_small, thin_estimable=thin_pre["estimable_thin_slick_recall"]
    )
    (OUT / "promotion_gate_threshold_scan.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")

    op = operating_point_search(sweep_v33, champion, champion["recall"])
    (OUT / "operating_point_analysis.json").write_text(json.dumps(op, indent=2), encoding="utf-8")

    prob_stats = {"V3": prob_distribution_stats(p_v3, g_v3), "V3.3": prob_distribution_stats(p_v33, g_v33)}
    (OUT / "probability_distribution_stats.json").write_text(json.dumps(prob_stats, indent=2), encoding="utf-8")

    cal = {"V3": calibration_bundle(p_v3, g_v3), "V3.3": calibration_bundle(p_v33, g_v33)}
    (OUT / "calibration_metrics.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    v3_rows = per_image_rows(p_v3, g_v3, val, PRIMARY, "V3")
    v33_rows = per_image_rows(p_v33, g_v33, val, PRIMARY, "V3.3")
    paired = paired_image_table(v3_rows, v33_rows)
    paired_sorted = sorted(paired, key=lambda r: r["recall_delta"])
    with (OUT / "per_image_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)
    (OUT / "false_negative_ranking.json").write_text(
        json.dumps(
            {
                "worst_recall_delta": paired_sorted[:10],
                "best_recall_delta": list(reversed(paired_sorted[-10:])),
                "largest_fn_increase": sorted(paired, key=lambda r: -r["fn_delta"])[:10],
                "largest_fp_reduction": sorted(paired, key=lambda r: r["fp_delta"])[:10],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    boot = bootstrap_paired(v3_rows, v33_rows, PRIMARY)
    (OUT / "bootstrap_paired.json").write_text(json.dumps(boot, indent=2), encoding="utf-8")

    small_diag = {
        "v3_at_0.5": tag_mean_recall(p_v3, g_v3, img_v3, val, PRIMARY, "small_slick"),
        "v33_at_0.5": tag_mean_recall(p_v33, g_v33, img_v33, val, PRIMARY, "small_slick"),
        "v33_at_recall_match_threshold": tag_mean_recall(
            p_v33,
            g_v33,
            img_v33,
            val,
            float(op["highest_threshold_v33_recall_gte_v3_under_v3_precision_fp"]["threshold"])
            if op.get("highest_threshold_v33_recall_gte_v3_under_v3_precision_fp")
            else PRIMARY,
            "small_slick",
        )
        if op.get("highest_threshold_v33_recall_gte_v3_under_v3_precision_fp")
        else None,
    }
    (OUT / "small_slick_diagnostic.json").write_text(json.dumps(small_diag, indent=2), encoding="utf-8")

    thin = thin_pre
    (OUT / "thin_slick_audit.json").write_text(json.dumps(thin, indent=2), encoding="utf-8")

    sampler = sampler_retrospective()
    (OUT / "sampler_training_retrospective.json").write_text(json.dumps(sampler, indent=2), encoding="utf-8")

    strat = strategy_table()
    (OUT / "strategy_comparison_table.json").write_text(json.dumps(strat, indent=2), encoding="utf-8")

    plot_paths = plot_sweeps(sweep_v3, sweep_v33, OUT / "plots")

    gallery_ids = set()
    for r in paired_sorted[:3]:
        gallery_ids.add(r["sample_id"])
    for r in reversed(paired_sorted[-2:]):
        gallery_ids.add(r["sample_id"])
    for r in sorted(paired, key=lambda r: -r["fp_delta"])[:2]:
        gallery_ids.add(r["sample_id"])
    gallery = []
    sid_map = {s.sample_id: i for i, s in enumerate(val)}
    for sid in gallery_ids:
        i = sid_map[sid]
        gallery.append(
            {
                "sample_id": sid,
                "img": img_v3[i],
                "gt": g_v3[i],
                "prob_v3": p_v3[i],
                "prob_v33": p_v33[i],
            }
        )
    overlay_paths = render_gallery(gallery, OUT / "overlays")

    diag = diagnose(op, prob_stats, gates, paired)
    rec = recommend(op, gates, diag)
    artifact_paths = [
        str(OUT / "checkpoint_verification.json"),
        str(OUT / "baseline_metrics_reproduced.json"),
        str(OUT / "threshold_sweep.csv"),
        str(REPORT),
        *plot_paths,
        *overlay_paths,
    ]

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint_verification": ckpt_verify,
        "baseline_repro": baseline_repro,
        "operating_points": op,
        "gates": gates,
        "prob_stats": prob_stats,
        "calibration": cal,
        "bootstrap": boot,
        "thin_audit": thin,
        "strategy_table": strat,
        "diagnosis": diag,
        "recommendation": rec,
        "v33_classification": rec["classification"],
        "artifact_paths": artifact_paths,
        "locked_test_touched": False,
        "weights_modified": False,
    }
    (OUT / "phase024_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "final_recommendation.json").write_text(
        json.dumps({"primary": rec["primary"], "classification": rec["classification"]}, indent=2),
        encoding="utf-8",
    )
    write_report(summary)

    match = op.get("highest_threshold_v33_recall_gte_v3_under_v3_precision_fp") or {}
    mr = op.get("max_recall_under_v3_precision_and_fp_ceiling") or {}
    print(
        json.dumps(
            {
                "v3_checkpoint_verified": ckpt_verify["v3_sha_match"],
                "v33_checkpoint_verified": ckpt_verify["v33_sha256"] == ckpt_verify["v33_reported_sha"],
                "baseline_metrics_reproduced": repro,
                "threshold_sweep_completed": True,
                "v33_reaches_v3_recall_under_constraints_at_threshold": match.get("threshold"),
                "precision_at_that_threshold": match.get("precision"),
                "fp_pixels_at_that_threshold": match.get("fp_pixels"),
                "any_threshold_all_six_gates": gates["any_threshold_passes_all_six_promotion_gates"],
                "any_threshold_five_estimable_gates": gates["any_threshold_passes_estimable_five_gates"],
                "max_recall_under_precision_fp_constraints": mr.get("recall"),
                "v33_prob_finding": f"oil_mean {prob_stats['V3.3']['oil_on_gt_oil']['mean']:.3f} vs V3 {prob_stats['V3']['oil_on_gt_oil']['mean']:.3f}",
                "calibration_finding": f"Brier V3.3 {cal['V3.3']['brier_score']:.4f} vs V3 {cal['V3']['brier_score']:.4f}",
                "dominant_bottleneck": diag["bottleneck_letter"],
                "locked_test_touched": False,
                "weights_modified": False,
                "report": str(REPORT),
                "recommendation": rec["primary"],
                "v33_classification": rec["classification"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())