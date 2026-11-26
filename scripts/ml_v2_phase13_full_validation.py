"""
Phase 0.13 — Full SOS val reconciliation + 839-patch evaluation.

Direct inference on all val patches (training-equivalent metrics).
API parity on stratified subset only.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from PIL import Image
from sklearn.metrics import auc, precision_recall_curve
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import (
    MASK_POLICY_VERSION,
    SosSentinelVvDataset,
    load_sos_pairs,
    preprocess_mask_array,
)
from ml.evaluation.metrics import (
    compute_pixel_metrics_masked,
    confusion_counts_masked,
    pixel_metrics_from_counts,
)
from ml.inference.sos_vv import CHECKPOINT_SHA256, default_checkpoint_path, load_sos_vv_model

OUT_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase013_full_validation"
PHASE012_SUMMARY = (
    ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase012_inference_validation" / "phase012_summary.json"
)
TRAIN_RESULT = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "training_result.json"
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
PHASE012_TEN = ["0", "101", "10", "661", "217", "705", "261", "620", "198", "107"]
DEFAULT_API = "http://127.0.0.1:8000/api/v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def collect_val_predictions(device: torch.device, batch_size: int = 8) -> Dict[str, Any]:
    pairs = load_sos_pairs("val")
    manifest_path = ROOT / "experiments/ml_v2/sos_vv_baseline_seed42/training_manifest.json"
    manifest_val = {str(x["sample_id"]) for x in json.loads(manifest_path.read_text(encoding="utf-8"))["val"]}
    pair_ids = {p.sample_id for p in pairs}
    if pair_ids != manifest_val or len(pairs) != 839:
        raise SystemExit(f"val count mismatch: loader={len(pairs)} manifest={len(manifest_val)}")

    ckpt = default_checkpoint_path(ROOT)
    if sha256_file(ckpt) != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint SHA256 mismatch")

    model, meta = load_sos_vv_model(ckpt, device=device, verify_sha=True)
    ds = SosSentinelVvDataset(pairs, seed=42, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    per_patch: List[Dict[str, Any]] = []
    prob_chunks: List[np.ndarray] = []
    true_chunks: List[np.ndarray] = []
    valid_chunks: List[np.ndarray] = []

    t0 = time.perf_counter()
    for batch in dl:
        x = batch["image"].to(device)
        y = batch["mask"]
        v = batch["valid"]
        logits = model(x)
        prob = torch.sigmoid(logits).cpu().numpy()
        for i in range(prob.shape[0]):
            sid = batch["sample_id"][i] if isinstance(batch["sample_id"], (list, tuple)) else str(batch["sample_id"][i])
            p_i = prob[i, 0]
            t_i = y[i, 0].numpy()
            v_i = v[i, 0].numpy()
            prob_chunks.append(p_i)
            true_chunks.append(t_i)
            valid_chunks.append(v_i)
            fg = float(t_i[v_i.astype(bool)].mean()) if v_i.any() else 0.0
            per_patch.append(
                {
                    "sample_id": str(sid),
                    "foreground_prevalence_valid": fg,
                    "valid_pixel_fraction": float(v_i.mean()),
                    "ambiguous_pixel_fraction": float(1.0 - v_i.mean()),
                    "has_oil": fg > 0.0,
                }
            )
    duration_s = time.perf_counter() - t0
    return {
        "per_patch_meta": per_patch,
        "prob_chunks": prob_chunks,
        "true_chunks": true_chunks,
        "valid_chunks": valid_chunks,
        "model_meta": meta,
        "inference_duration_s": duration_s,
        "n_patches": len(per_patch),
    }


def micro_metrics(prob_chunks, true_chunks, valid_chunks, threshold: float) -> Dict[str, float]:
    tp = fp = fn = tn = 0.0
    for prob, yt, valid in zip(prob_chunks, true_chunks, valid_chunks):
        pred = (prob >= threshold).astype(np.float32)
        c = confusion_counts_masked(yt, pred, valid)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
        tn += c["tn"]
    return pixel_metrics_from_counts(tp, fp, fn, tn)


def macro_metrics(prob_chunks, true_chunks, valid_chunks, threshold: float) -> Dict[str, float]:
    dices, ious, precs, recs = [], [], [], []
    for prob, yt, valid in zip(prob_chunks, true_chunks, valid_chunks):
        pred = (prob >= threshold).astype(np.float32)
        c = confusion_counts_masked(yt, pred, valid)
        m = pixel_metrics_from_counts(float(c["tp"]), float(c["fp"]), float(c["fn"]), float(c["tn"]))
        dices.append(m["dice"])
        ious.append(m["iou"])
        precs.append(m["precision"])
        recs.append(m["recall"])
    return {
        "macro_dice": float(np.mean(dices)),
        "macro_iou": float(np.mean(ious)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "macro_dice_std": float(np.std(dices)),
        "n_patches": len(dices),
    }


def per_patch_metrics(prob, yt, valid, threshold: float) -> Dict[str, float]:
    pred = (prob >= threshold).astype(np.float32)
    c = confusion_counts_masked(yt, pred, valid)
    return pixel_metrics_from_counts(float(c["tp"]), float(c["fp"]), float(c["fn"]), float(c["tn"]))


def threshold_sweep(prob_chunks, true_chunks, valid_chunks, thresholds: List[float]) -> List[Dict[str, float]]:
    rows = []
    for thr in thresholds:
        micro = micro_metrics(prob_chunks, true_chunks, valid_chunks, thr)
        macro = macro_metrics(prob_chunks, true_chunks, valid_chunks, thr)
        rows.append({"threshold": thr, **micro, **macro})
    return rows


def pr_auc_global(prob_chunks, true_chunks, valid_chunks) -> float:
    v_all = np.concatenate([v.ravel() for v in valid_chunks])
    t_all = np.concatenate([t.ravel() for t in true_chunks])
    p_all = np.concatenate([p.ravel() for p in prob_chunks])
    yt = t_all[v_all.astype(bool)].astype(np.uint8)
    yp = p_all[v_all.astype(bool)].astype(np.float32)
    m = compute_pixel_metrics_masked(
        t_all.reshape(-1, 1),
        (p_all >= 0.5).astype(np.float32).reshape(-1, 1),
        v_all.reshape(-1, 1),
        y_prob=p_all.reshape(-1, 1),
    )
    return float(m["pr_auc"])


def stratify(per_patch_meta, prob_chunks, true_chunks, valid_chunks, threshold: float = 0.5) -> Dict[str, Any]:
    enriched = []
    for meta, prob, yt, valid in zip(per_patch_meta, prob_chunks, true_chunks, valid_chunks):
        m = per_patch_metrics(prob, yt, valid, threshold)
        fg = meta["foreground_prevalence_valid"]
        if fg < 0.05:
            bucket = "near_empty"
        elif fg < 0.30:
            bucket = "small_slick"
        else:
            bucket = "large_slick"
        enriched.append({**meta, **m, "bucket": bucket, "oil_label": "oil" if meta["has_oil"] else "negative"})

    def agg_bucket(name: str) -> Dict[str, Any]:
        rows = [r for r in enriched if r["bucket"] == name]
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            "macro_dice": float(np.mean([r["dice"] for r in rows])),
            "macro_precision": float(np.mean([r["precision"] for r in rows])),
            "macro_recall": float(np.mean([r["recall"] for r in rows])),
        }

    oil_rows = [r for r in enriched if r["oil_label"] == "oil"]
    neg_rows = [r for r in enriched if r["oil_label"] == "negative"]

    worst = sorted(enriched, key=lambda r: r["dice"])[:12]
    best = sorted(enriched, key=lambda r: r["dice"], reverse=True)[:12]
    fp_heavy = sorted(enriched, key=lambda r: r["fp_pixels"], reverse=True)[:12]
    fn_heavy = sorted(enriched, key=lambda r: r["fn_pixels"], reverse=True)[:12]

    return {
        "by_coverage_bucket": {b: agg_bucket(b) for b in ("near_empty", "small_slick", "large_slick")},
        "oil_patches": {"n": len(oil_rows), "macro_dice": float(np.mean([r["dice"] for r in oil_rows])) if oil_rows else None},
        "negative_patches": {
            "n": len(neg_rows),
            "macro_dice": float(np.mean([r["dice"] for r in neg_rows])) if neg_rows else None,
        },
        "worst_dice_ids": [r["sample_id"] for r in worst],
        "best_dice_ids": [r["sample_id"] for r in best],
        "fp_heavy_ids": [r["sample_id"] for r in fp_heavy],
        "fn_heavy_ids": [r["sample_id"] for r in fn_heavy],
        "enriched_count": len(enriched),
    }


def save_gallery(sample_ids: List[str], prob_chunks, true_chunks, valid_chunks, per_meta, tag: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    id_to_idx = {m["sample_id"]: i for i, m in enumerate(per_meta)}
    pairs = {p.sample_id: p for p in load_sos_pairs("val")}
    out = OUT_DIR / "gallery" / tag
    out.mkdir(parents=True, exist_ok=True)
    for sid in sample_ids:
        idx = id_to_idx[sid]
        prob = prob_chunks[idx]
        yt = true_chunks[idx]
        valid = valid_chunks[idx]
        p = pairs[sid]
        im = np.array(Image.open(p.image_path))
        if im.ndim == 3:
            im = im[:, :, 0]
        gt = yt * valid
        pred = (prob >= 0.5).astype(np.float32) * valid
        overlay = np.stack([im / 255.0] * 3, axis=-1)
        overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.4, 0, 1)
        overlay[..., 2] = np.clip(overlay[..., 2] + gt * 0.4, 0, 1)
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
        ax[0].imshow(im, cmap="gray")
        ax[0].set_title("SAR")
        ax[1].imshow(gt, cmap="gray")
        ax[1].set_title("GT")
        ax[2].imshow(pred, cmap="gray")
        ax[2].set_title("Pred@0.5")
        ax[3].imshow(overlay)
        ax[3].set_title("Overlay")
        for a in ax:
            a.axis("off")
        fig.suptitle(f"{sid} ({tag})")
        fig.savefig(out / f"{sid}.png", dpi=100)
        plt.close(fig)


def decode_api_prob(payload: Dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(payload["data_base64"])
    return np.frombuffer(raw, dtype=np.float32).reshape(payload["shape"])


def api_parity(
    base_url: str,
    sample_ids: List[str],
    thresholds: List[float],
    direct_probs: Dict[str, np.ndarray],
    force_cpu: bool = True,
) -> Dict[str, Any]:
    pairs = {p.sample_id: p for p in load_sos_pairs("val")}
    max_diff = 0.0
    failures: List[str] = []
    for sid in sample_ids:
        path = pairs[sid].image_path
        for thr in thresholds:
            with path.open("rb") as fh:
                r = requests.post(
                    f"{base_url}/ml/sos-vv/experimental/infer",
                    params={
                        "threshold": thr,
                        "force_cpu": force_cpu,
                        "include_probability_map": True,
                        "include_visualization": False,
                    },
                    files={"file": (path.name, fh, "image/png")},
                    timeout=120,
                )
            if r.status_code != 200:
                failures.append(f"{sid}@{thr}: HTTP {r.status_code}")
                continue
            pmap = decode_api_prob(r.json()["probability_map"])
            d = float(np.max(np.abs(pmap - direct_probs[sid])))
            max_diff = max(max_diff, d)
    return {"n_calls": len(sample_ids) * len(thresholds), "max_abs_prob_diff": max_diff, "failures": failures}


def metric_reconciliation_doc(micro_839: Dict[str, float], phase012_agg: Optional[Dict[str, float]]) -> Dict[str, Any]:
    epoch3 = {}
    if TRAIN_RESULT.is_file():
        hist = json.loads(TRAIN_RESULT.read_text(encoding="utf-8"))["history"]
        e3 = next(h for h in hist if h["epoch"] == 3)
        epoch3 = {
            "dice": e3["val_dice"],
            "iou": e3["val_iou"],
            "precision": e3["val_precision"],
            "recall": e3["val_recall"],
            "pr_auc": e3["val_pr_auc"],
        }
    return {
        "protocol_training_validate_epoch": {
            "mask_binarisation": "raw>=200 -> foreground; valid = (0 or >=200)",
            "mask_policy_version": MASK_POLICY_VERSION,
            "threshold": 0.5,
            "probability": "sigmoid(logits)",
            "aggregation_primary": "global pixel (micro) TP/FP/FN/TN over all val patches",
            "dice_iou": "pixel_metrics_from_counts on global confusion",
            "pr_auc": "sklearn precision_recall_curve on all valid pixels (subsample cap 1.5M)",
            "preprocessing": "SosSentinelVvDataset divide_by_255 RGB collapse",
        },
        "protocol_phase012_ten_patch": {
            "same_mask_policy": True,
            "same_threshold_default": 0.5,
            "same_metric_functions": "confusion_counts_masked + pixel_metrics_from_counts",
            "aggregation": "global pixel (micro) over 10 selected patches only",
            "sample_selection": "Phase 0.10 error-analysis IDs (hard cases), not random val",
        },
        "epoch3_logged_metrics": epoch3,
        "full_839_micro_recomputed": {k: micro_839[k] for k in ("dice", "iou", "precision", "recall")},
        "phase012_ten_micro_reported": phase012_agg,
        "primary_explanation": (
            "Micro metrics use the same masked-pixel protocol at threshold 0.5. "
            "The 0.631 Dice (Phase 0.12) is dominated by intentional selection of difficult "
            "patches (high FP / high FN). The 0.7822 Dice is global micro over all 839 val patches."
        ),
        "secondary_explanation_macro_vs_micro": (
            "Macro-averaged per-patch Dice can differ from micro global Dice when patch difficulty varies."
        ),
    }


def plot_curves(sweep: List[Dict[str, float]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    th = [r["threshold"] for r in sweep]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, key, title in [
        (axes[0, 0], "precision", "Precision (micro)"),
        (axes[0, 1], "recall", "Recall (micro)"),
        (axes[0, 2], "dice", "Dice (micro)"),
        (axes[1, 0], "iou", "IoU (micro)"),
        (axes[1, 1], "macro_dice", "Dice (macro)"),
        (axes[1, 2], "false_positive_rate", "FPR (micro)"),
    ]:
        ax.plot(th, [r[key] for r in sweep])
        ax.set_title(title)
        ax.set_xlabel("threshold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "plots" / "threshold_curves_full_val.png", dpi=120)
    plt.close(fig)


def frontend_qa_notes() -> Dict[str, Any]:
    return {
        "route": "http://127.0.0.1:5173/detection",
        "automated": {
            "detection_page_http_200": _http_ok("http://127.0.0.1:5173/detection"),
            "api_invalid_size_422": "verified Phase 0.12",
            "api_invalid_channels_422": "verified Phase 0.12",
        },
        "manual_browser_checklist": [
            "Select SOS VV-only U-Net (EXPERIMENTAL)",
            "Upload sentinel_0.png from val partition",
            "Confirm overlay + heatmap render",
            "Move threshold slider 0.35->0.65 and re-run",
            "Upload invalid 128x128 PNG and confirm error toast/message",
        ],
        "ui_wiring": {
            "upload": "SosVvExperimentalPanel file input -> FormData POST infer",
            "threshold": "slider state -> query param threshold",
            "visualization": "API visualization * _png_base64 rendered as img src",
        },
    }


def _http_ok(url: str) -> Optional[int]:
    try:
        return requests.get(url, timeout=10).status_code
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--api-base", default=DEFAULT_API)
    ap.add_argument("--api-parity-samples", type=int, default=48)
    ap.add_argument("--skip-api", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "plots").mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    data = collect_val_predictions(device)

    prob_chunks = data["prob_chunks"]
    true_chunks = data["true_chunks"]
    valid_chunks = data["valid_chunks"]
    meta = data["per_patch_meta"]

    micro_50 = micro_metrics(prob_chunks, true_chunks, valid_chunks, 0.5)
    macro_50 = macro_metrics(prob_chunks, true_chunks, valid_chunks, 0.5)
    micro_50["valid_pixels"] = int(sum(v.sum() for v in valid_chunks))
    micro_50["foreground_prevalence"] = float(
        np.concatenate([t[v.astype(bool)] for t, v in zip(true_chunks, valid_chunks)]).mean()
    )
    empty = [m for m in meta if m["foreground_prevalence_valid"] == 0.0]
    empty_metrics = macro_metrics(
        [prob_chunks[i] for i, m in enumerate(meta) if m["foreground_prevalence_valid"] == 0.0],
        [true_chunks[i] for i, m in enumerate(meta) if m["foreground_prevalence_valid"] == 0.0],
        [valid_chunks[i] for i, m in enumerate(meta) if m["foreground_prevalence_valid"] == 0.0],
        0.5,
    ) if empty else {"n_patches": 0}

    pr_auc = pr_auc_global(prob_chunks, true_chunks, valid_chunks)
    sweep = threshold_sweep(prob_chunks, true_chunks, valid_chunks, THRESHOLDS)
    plot_curves(sweep)

    best_dice_row = max(sweep, key=lambda r: r["dice"])

    strat = stratify(meta, prob_chunks, true_chunks, valid_chunks, 0.5)
    save_gallery(strat["worst_dice_ids"][:8], prob_chunks, true_chunks, valid_chunks, meta, "worst_dice")
    save_gallery(strat["fp_heavy_ids"][:8], prob_chunks, true_chunks, valid_chunks, meta, "false_positive")
    save_gallery(strat["fn_heavy_ids"][:8], prob_chunks, true_chunks, valid_chunks, meta, "missed_oil")
    save_gallery(strat["best_dice_ids"][:8], prob_chunks, true_chunks, valid_chunks, meta, "best_dice")

    phase012_agg = None
    if PHASE012_SUMMARY.is_file():
        phase012_agg = json.loads(PHASE012_SUMMARY.read_text(encoding="utf-8")).get("aggregate_at_0_50")

    # ten-patch micro recomputed from full run
    id_to_i = {m["sample_id"]: i for i, m in enumerate(meta)}
    ten_prob = [prob_chunks[id_to_i[s]] for s in PHASE012_TEN]
    ten_true = [true_chunks[id_to_i[s]] for s in PHASE012_TEN]
    ten_valid = [valid_chunks[id_to_i[s]] for s in PHASE012_TEN]
    ten_micro = micro_metrics(ten_prob, ten_true, ten_valid, 0.5)

    reconciliation = metric_reconciliation_doc(micro_50, phase012_agg)
    reconciliation["ten_patch_micro_recomputed_from_full_run"] = ten_micro
    reconciliation["matches_phase012_aggregate"] = (
        phase012_agg is not None and abs(ten_micro["dice"] - phase012_agg["dice"]) < 1e-4
    )

    direct_probs = {m["sample_id"]: prob_chunks[i] for i, m in enumerate(meta)}
    rng = random.Random(42)
    parity_ids = list(direct_probs.keys())
    rng.shuffle(parity_ids)
    parity_ids = parity_ids[: args.api_parity_samples]
    parity_thr = [0.35, 0.5, 0.65]
    api_parity_result = {"skipped": True}
    if not args.skip_api:
        try:
            requests.get(f"{args.api_base}/health", timeout=5).raise_for_status()
            api_parity_result = api_parity(args.api_base, parity_ids, parity_thr, direct_probs)
            api_parity_result["skipped"] = False
        except Exception as e:
            api_parity_result = {"skipped": True, "error": str(e)}

    summary = {
        "phase": "0.13",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "mask_policy_version": MASK_POLICY_VERSION,
        "n_val_patches": 839,
        "metric_reconciliation": reconciliation,
        "full_val_micro_at_0_50": {**micro_50, "pr_auc": pr_auc},
        "full_val_macro_at_0_50": macro_50,
        "empty_mask_macro_at_0_50": empty_metrics,
        "threshold_sweep": sweep,
        "best_micro_dice_threshold": best_dice_row,
        "stratified_analysis": strat,
        "api_parity": api_parity_result,
        "frontend_qa": frontend_qa_notes(),
        "recommended_operating_threshold": {
            "default": 0.50,
            "rationale": "Matches training early-stop selection and Phase 0.10/0.11/0.12 contract",
            "best_micro_dice_on_sweep": best_dice_row["threshold"],
        },
        "limitations": [
            "Patch-level SOS val only; scene lineage not independent",
            "Macro vs micro differ under class imbalance across patches",
            "Phase 0.12 ten-patch slice is not representative of full val",
        ],
    }

    (OUT_DIR / "phase013_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_DIR / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
        w.writeheader()
        w.writerows(sweep)

    print(
        json.dumps(
            {
                "micro_dice": micro_50["dice"],
                "macro_dice": macro_50["macro_dice"],
                "epoch3_logged_dice": reconciliation.get("epoch3_logged_metrics", {}).get("dice"),
                "ten_patch_dice": ten_micro["dice"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
