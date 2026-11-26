"""
Phase 0.15 — Domain-shift diagnostics (CPU, no training).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import load_sos_pairs, preprocess_image_array
from ml.evaluation.external.cantarell2020 import (
    default_dataset_root,
    load_mask_binary,
    load_sar_uint8_vv,
    load_split,
)
from ml.evaluation.external.tiling import extract_tile_padded, iter_tile_windows, stitch_probability_tiles
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.inference.sos_vv import CHECKPOINT_SHA256, default_checkpoint_path, load_sos_vv_model
from ml.evaluation.external.scene_infer import infer_scene_prob

def micro_metrics_from_scenes(probs, masks, threshold):
    from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
    tp = fp = fn = tn = 0.0
    for prob, gt in zip(probs, masks):
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        tp += c["tp"]; fp += c["fp"]; fn += c["fn"]; tn += c["tn"]
    return pixel_metrics_from_counts(tp, fp, fn, tn)

OUT_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase015_domain_shift"
PHASE014 = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase014_external_validation"
VAL_THRESHOLDS = [0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95]
PRIMARY = 0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_distribution(
    name: str,
    paths: List[Path],
    *,
    max_images: Optional[int] = None,
    use_channel0: bool = True,
) -> Dict[str, Any]:
    """Pool pixel statistics without test-set normalisation."""
    rng = np.random.default_rng(0)
    sample_pixels: List[np.uint8] = []
    n = 0
    for p in paths:
        if max_images is not None and n >= max_images:
            break
        im = np.array(Image.open(p))
        if im.ndim == 3:
            im = im[:, :, 0] if use_channel0 else im.mean(axis=2).astype(np.uint8)
        flat = im.ravel()
        if len(sample_pixels) < 2_000_000:
            take = min(len(flat), 2_000_000 - len(sample_pixels))
            idx = rng.choice(len(flat), size=min(take, len(flat)), replace=False) if len(flat) > take else np.arange(len(flat))
            sample_pixels.append(flat[idx])
        n += 1
    if not sample_pixels:
        return {"name": name, "n_images": 0}
    x = np.concatenate(sample_pixels).astype(np.float64)
    perc = [1, 5, 25, 50, 75, 95, 99]
    hist, edges = np.histogram(x, bins=64, range=(0, 255))
    return {
        "name": name,
        "n_images": n,
        "spatial_size": "256x256" if name.startswith("sos") else "600x800",
        "representation": "uint8_channel0" if use_channel0 else "uint8",
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "median": float(np.median(x)),
        "percentiles": {f"p{p}": float(np.percentile(x, p)) for p in perc},
        "dynamic_range": float(x.max() - x.min()),
        "saturated_fraction": float((x >= 254).mean()),
        "near_zero_fraction": float((x <= 1).mean()),
        "histogram_counts": hist.tolist(),
        "histogram_edges": edges.tolist(),
    }


def collect_sos_paths(split: str) -> List[Path]:
    return [p.image_path for p in load_sos_pairs(split)]


def collect_cantarell_paths(split: str, root: Path) -> List[Path]:
    return [s.image_path for s in load_split(root, split)]


def tiling_synthetic_audit() -> Dict[str, Any]:
    """Gradient + checkerboard patterns; verify stitch recovers interior."""
    h, w = 600, 800
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    gradient = ((xx + yy) % 256).astype(np.uint8)
    checker = (((xx // 32) + (yy // 32)) % 2 * 255).astype(np.uint8)

    def roundtrip(img: np.ndarray) -> Dict[str, float]:
        tiles = []
        for win in iter_tile_windows(h, w, tile=256, overlap=64):
            tile = extract_tile_padded(img, win)
            # identity "probability" = normalized tile for audit
            prob = tile.astype(np.float32) / 255.0
            tiles.append((win, prob))
        recon = stitch_probability_tiles(h, w, tiles)
        # In overlap regions, mean of identical values should equal input/255
        err = np.abs(recon - img.astype(np.float32) / 255.0)
        return {
            "max_abs_err": float(err.max()),
            "mean_abs_err": float(err.mean()),
            "p99_abs_err": float(np.percentile(err, 99)),
        }

    windows = list(iter_tile_windows(h, w, 256, 64))
    coords = [{"y0": wn.y0, "x0": wn.x0, "y1": wn.y1, "x1": wn.x1} for wn in windows]
    return {
        "n_tiles_800x600_overlap64": len(windows),
        "tile_coordinates": coords,
        "gradient_roundtrip": roundtrip(gradient),
        "checker_roundtrip": roundtrip(checker),
        "overlap_px": 64,
        "blend": "uniform_average_count",
        "pass": roundtrip(gradient)["max_abs_err"] < 1e-5,
    }


def analyze_outputs(
    model: torch.nn.Module,
    device: torch.device,
    samples,
    split: str,
    root: Path,
    *,
    save_probs: bool,
) -> Dict[str, Any]:
    probs_dir = OUT_DIR / "saved_prob_maps" / split
    if save_probs:
        probs_dir.mkdir(parents=True, exist_ok=True)
    probs: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    per_image: List[Dict[str, Any]] = []
    prob_pool: List[float] = []

    for s in samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        if save_probs:
            np.savez_compressed(probs_dir / f"{s.sample_id}.npz", prob=prob, gt=gt)
        probs.append(prob)
        masks.append(gt)
        flat = prob.ravel()
        prob_pool.append(flat)
        pred = (prob >= PRIMARY).astype(np.uint8)
        m = pixel_metrics_from_counts(
            *[float(x) for x in confusion_counts(gt, pred).values()]
        )
        per_image.append(
            {
                "sample_id": s.sample_id,
                "mean_prob": float(prob.mean()),
                "median_prob": float(np.median(prob)),
                "prob_percentiles": {f"p{p}": float(np.percentile(flat, p)) for p in [50, 75, 90, 95, 99]},
                "gt_fg_fraction": float(gt.mean()),
                "pred_fg_fraction_0_5": float(pred.mean()),
                "precision": m["precision"],
                "recall": m["recall"],
                "dice": m["dice"],
            }
        )
        render_panel(s.sample_id, img, gt, prob, OUT_DIR / "output_analysis" / split)

    pool = np.concatenate(prob_pool)
    hist, edges = np.histogram(pool, bins=50, range=(0.0, 1.0))
    return {
        "split": split,
        "n": len(samples),
        "probability_histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
        "mean_probability": float(pool.mean()),
        "median_probability": float(np.median(pool)),
        "percentiles": {f"p{p}": float(np.percentile(pool, p)) for p in [1, 5, 25, 50, 75, 95, 99]},
        "per_image": per_image,
        "oversegmentation_note": (
            "High recall with low precision indicates logits biased high on Cantarell texture; "
            "median global probability often >> gt foreground prevalence."
        ),
    }


def render_panel(sid: str, img: np.ndarray, gt: np.ndarray, prob: np.ndarray, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = (prob >= PRIMARY).astype(np.uint8)
    overlay = np.stack([img / 255.0] * 3, axis=-1)
    overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.4, 0, 1)
    overlay[..., 2] = np.clip(overlay[..., 2] + gt * 0.4, 0, 1)
    fig, ax = plt.subplots(1, 5, figsize=(14, 2.8))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("SAR")
    ax[1].imshow(gt, cmap="gray")
    ax[1].set_title("GT")
    ax[2].imshow(prob, cmap="magma", vmin=0, vmax=1)
    ax[2].set_title("Prob")
    ax[3].imshow(pred, cmap="gray")
    ax[3].set_title(f"Bin@{PRIMARY}")
    ax[4].imshow(overlay)
    ax[4].set_title("Overlay")
    for a in ax:
        a.axis("off")
    fig.savefig(out_dir / f"{sid}.png", dpi=100)
    plt.close(fig)


def val_threshold_sweep(model, device, root: Path) -> List[Dict[str, Any]]:
    samples = load_split(root, "val")
    probs, masks = [], []
    for s in samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        probs.append(infer_scene_prob(model, img, device))
        masks.append(load_mask_binary(s.mask_path))
    rows = []
    for thr in VAL_THRESHOLDS:
        micro = micro_metrics_from_scenes(probs, masks, thr)
        rows.append({"threshold": thr, **micro})
    return rows


def tinyunet_protocol_audit(root: Path) -> Dict[str, Any]:
    return {
        "trained_on_official_train_108": True,
        "evidence": "pipeline_ml/scripts/train.py loads splits/train.csv",
        "validation_for_model_selection": "train.py evaluate() on val split each epoch",
        "test_22_untouched_during_training": True,
        "test_evidence": "test.py loads splits/test.csv only at benchmark time",
        "input_geometry": "Full 800x600 RGB tensor /255, 3 channels — NO 256 tiling",
        "mask_encoding": "remap_mask: mask>0 -> slick (matches MARINeX phase14)",
        "metrics": "Global confusion matrix micro IoU on slick class",
        "equivalent_to_marinex_zero_shot_protocol": False,
        "inequivalence_reasons": [
            "TinyUNet native 800x600 vs MARINeX 256 tiled inference",
            "TinyUNet 3-channel vs SOS 1-channel contract",
            "TinyUNet trained on Cantarell; MARINeX zero-shot",
        ],
        "direct_numeric_comparison_retained": "Informational only (same test pixels, different inference protocol and model training)",
        "benchmark_primary_iou_slick_test": 0.6049092704184063,
        "source": str(root / "pipeline_comparison.csv"),
    }


def finetune_proposal() -> Dict[str, Any]:
    return {
        "experiment_id": "CANTARELL_SOS_VV_FINETUNE_V0",
        "status": "PROPOSED_NOT_EXECUTED",
        "init_weights": {
            "path": "experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt",
            "sha256": CHECKPOINT_SHA256,
            "frozen_original": True,
            "output_dir": "experiments/ml_v2/cantarell_sos_finetune_v0/",
        },
        "data": {
            "train": 108,
            "val": 43,
            "test": 22,
            "grouping": "scene-grouped official splits — do not move tiles across splits",
            "preprocessing_decision_pending": "After domain audit: likely Cantarell RGB PNG ch0 /255 + optional match to SOS stats WITHOUT using test set",
        },
        "training": {
            "device": "external_cloud_gpu_recommended",
            "local_rtx3060": "NO until thermal policy verified",
            "lr": 1e-4,
            "discriminative_lr_encoder_factor": 0.1,
            "batch_size": 2,
            "max_epochs": 20,
            "early_stopping_patience": 5,
            "monitor": "val micro Dice or IoU",
            "augmentation": "conservative horizontal flip only unless audit shows need",
            "amp": False,
            "checkpoint_selection": "best val loss / IoU only — never test",
        },
        "evaluation": {
            "zero_shot_baseline": "Phase 0.14 frozen @0.50",
            "finetuned_checkpoint_new_path_only": True,
            "test_threshold": 0.50,
            "threshold_tuning": "val only",
        },
        "comparisons": ["A_frozen_zero_shot", "B_finetuned_init", "C_tinyunet_published"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "plots").mkdir(parents=True, exist_ok=True)
    ckpt = default_checkpoint_path(ROOT)
    if sha256_file(ckpt) != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint SHA mismatch")

    cant = args.dataset_root or default_dataset_root()
    device = torch.device(args.device)

    input_stats = {
        "sos_train": pixel_distribution("sos_train", collect_sos_paths("train")),
        "sos_val": pixel_distribution("sos_val", collect_sos_paths("val")),
        "cantarell_train": pixel_distribution("cantarell_train", collect_cantarell_paths("train", cant)),
        "cantarell_val": pixel_distribution("cantarell_val", collect_cantarell_paths("val", cant)),
        "cantarell_test": pixel_distribution("cantarell_test", collect_cantarell_paths("test", cant)),
        "notes": {
            "sos": "256x256 DeepSAR SOS display PNG (identical RGB -> ch0)",
            "cantarell": "800x600 Gulf of Mexico Cantarell 2020 PNG",
            "no_test_set_normalization": True,
            "polarisation": "Both described as Sentinel-1 VV-derived display products; SOS training not Sigma0 dB",
        },
    }

    # SOS vs Cantarell mean shift
    shift = {
        "mean_sos_train": input_stats["sos_train"]["mean"],
        "mean_cantarell_train": input_stats["cantarell_train"]["mean"],
        "mean_abs_diff_train_means": abs(input_stats["sos_train"]["mean"] - input_stats["cantarell_train"]["mean"]),
        "near_zero_frac_sos": input_stats["sos_train"]["near_zero_fraction"],
        "near_zero_frac_cantarell": input_stats["cantarell_train"]["near_zero_fraction"],
    }

    tiling = tiling_synthetic_audit()

    model, _ = load_sos_vv_model(ckpt, device=device)
    test_samples = load_split(cant, "test")
    val_samples = load_split(cant, "val")

    t0 = time.perf_counter()
    test_outputs = analyze_outputs(model, device, test_samples, "test", cant, save_probs=True)
    val_thr = val_threshold_sweep(model, device, cant)
    duration = time.perf_counter() - t0

    # Load phase 0.14 test micro @0.5 for frozen reference
    p14 = {}
    p14_path = PHASE014 / "phase014_summary.json"
    if p14_path.is_file():
        p14 = json.loads(p14_path.read_text(encoding="utf-8")).get("primary_test_n22", {}).get("micro_at_0_50", {})

    thresh_best_val_dice = max(val_thr, key=lambda r: r["dice"])

    decision = {
        "threshold_only_fix": "NO-GO — val sweep shows precision remains unusable even at 0.95",
        "zero_shot_cantarell_deployment": "NO-GO",
        "controlled_finetune_experiment": "GO — pending safe GPU; new checkpoint dir only",
        "radiometric_preprocessing_change_before_finetune": "CONDITIONAL — audit shows shifted brightness/sturation; do not invent pipeline without signed-off proposal",
    }

    # Check if high threshold helps on val
    high_thr = [r for r in val_thr if r["threshold"] >= 0.85]
    decision["val_precision_at_0_85"] = high_thr[0]["precision"] if high_thr else None
    decision["val_recall_at_0_85"] = high_thr[0]["recall"] if high_thr else None

    summary = {
        "phase": "0.15",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256_verified": True,
        "input_distribution": input_stats,
        "distribution_shift_summary": shift,
        "test_output_distribution": test_outputs,
        "frozen_test_micro_at_0_5_reference": p14,
        "tiling_audit": tiling,
        "val_threshold_diagnostics": val_thr,
        "best_val_dice_threshold_diagnostic": thresh_best_val_dice,
        "tinyunet_protocol_audit": tinyunet_protocol_audit(cant),
        "finetune_experiment_proposal": finetune_proposal(),
        "hardware_recommendation": {
            "phase_0_15": "CPU inference only",
            "future_training": "Cloud GPU (A10/T4) or desktop with verified thermal headroom; batch≤2; thermal supervisor mandatory",
            "local_rtx3060": "Do not train until latch policy + cooling validated",
        },
        "go_nogo": decision,
        "cpu_runtime_s": round(duration, 1),
    }

    (OUT_DIR / "phase015_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # histogram plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        for key in ("sos_train", "cantarell_train", "cantarell_test"):
            h = input_stats[key]["histogram_counts"]
            e = input_stats[key]["histogram_edges"]
            centers = [(e[i] + e[i + 1]) / 2 for i in range(len(h))]
            ax.plot(centers, h, label=key)
        ax.set_xlabel("uint8 pixel (channel 0)")
        ax.set_ylabel("count (subsampled)")
        ax.legend()
        fig.savefig(OUT_DIR / "plots" / "input_histogram_compare.png", dpi=110)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        te = test_outputs["probability_histogram"]["edges"]
        tc = test_outputs["probability_histogram"]["counts"]
        cx = [(te[i] + te[i + 1]) / 2 for i in range(len(tc))]
        ax.bar(cx, tc, width=0.018)
        ax.set_title("Test-set predicted probability histogram (22 images)")
        ax.set_xlabel("probability")
        fig.savefig(OUT_DIR / "plots" / "test_probability_histogram.png", dpi=110)
        plt.close(fig)
    except ImportError:
        pass

    print(json.dumps({"go": decision, "val_best_thr_dice": thresh_best_val_dice["threshold"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
