"""
Phase 0.14 — External Cantarell 2020 generalisation evaluation (frozen SOS VV U-Net).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.external.cantarell2020 import (
    compatibility_audit,
    default_dataset_root,
    load_mask_binary,
    load_sar_uint8_vv,
    load_split,
    write_provenance_manifest,
)
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.evaluation.external.tiling import extract_tile_padded, iter_tile_windows, stitch_probability_tiles
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.inference.sos_vv import CHECKPOINT_SHA256, default_checkpoint_path, load_sos_vv_model, preprocess_for_inference

OUT_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase014_external_validation"
ZIP_MD5 = "6ccf0b2c83b3958527e15e34c8c4d5b1"
THRESHOLDS = [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75]
PRIMARY_THRESHOLD = 0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def micro_metrics_from_scenes(
    probs: List[np.ndarray],
    masks: List[np.ndarray],
    threshold: float,
) -> Dict[str, float]:
    tp = fp = fn = tn = 0.0
    for prob, gt in zip(probs, masks):
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
        tn += c["tn"]
    return pixel_metrics_from_counts(tp, fp, fn, tn)


def macro_image_metrics(probs: List[np.ndarray], masks: List[np.ndarray], threshold: float) -> Dict[str, float]:
    dices, ious = [], []
    for prob, gt in zip(probs, masks):
        pred = (prob >= threshold).astype(np.uint8)
        c = confusion_counts(gt, pred)
        m = pixel_metrics_from_counts(float(c["tp"]), float(c["fp"]), float(c["fn"]), float(c["tn"]))
        dices.append(m["dice"])
        ious.append(m["iou"])
    return {"macro_dice": float(np.mean(dices)), "macro_iou": float(np.mean(ious)), "macro_dice_std": float(np.std(dices))}


def object_counts(gt: np.ndarray, pred: np.ndarray, min_area: int = 25) -> Dict[str, int]:
    from scipy import ndimage

    def _objs(m):
        lab, n = ndimage.label(m.astype(bool))
        areas = ndimage.sum(np.ones_like(m), lab, range(1, n + 1)) if n else []
        return int(sum(1 for a in areas if a >= min_area))

    return {
        "gt_objects_ge_min_area": _objs(gt),
        "pred_objects_ge_min_area": _objs(pred),
        "note": "Connected components on binary masks; each component is a slick region, not necessarily one physical spill.",
    }


def render_test_gallery(
    sample_id: str,
    image_u8: np.ndarray,
    gt: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    out_dir: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pred = (prob >= threshold).astype(np.uint8)
    overlay = np.stack([image_u8 / 255.0] * 3, axis=-1)
    overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.45, 0, 1)
    overlay[..., 2] = np.clip(overlay[..., 2] + gt * 0.45, 0, 1)
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.2))
    ax[0].imshow(image_u8, cmap="gray")
    ax[0].set_title("SAR (VV display)")
    ax[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("GT slick")
    ax[2].imshow(pred, cmap="gray")
    ax[2].set_title(f"Pred@{threshold:.2f}")
    ax[3].imshow(overlay)
    ax[3].set_title("Overlay")
    ax[4].imshow(prob, cmap="magma", vmin=0, vmax=1)
    ax[4].set_title("Probability")
    for a in ax:
        a.axis("off")
    fig.suptitle(sample_id)
    fig.savefig(out_dir / f"{sample_id}.png", dpi=110)
    plt.close(fig)


def evaluate_split(
    model: torch.nn.Module,
    device: torch.device,
    root: Path,
    split: str,
    *,
    save_gallery: bool = False,
) -> Dict[str, Any]:
    samples = load_split(root, split)
    probs: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    per_image: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    gallery_dir = OUT_DIR / "gallery" / split
    if save_gallery:
        gallery_dir.mkdir(parents=True, exist_ok=True)

    for s in samples:
        img_u8, img_meta = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        if img_u8.shape != gt.shape:
            raise ValueError(f"shape mismatch {s.sample_id}")
        prob = infer_scene_prob(model, img_u8, device)
        probs.append(prob)
        masks.append(gt)
        m = pixel_metrics_from_counts(
            *[float(x) for x in confusion_counts(gt, (prob >= PRIMARY_THRESHOLD).astype(np.uint8)).values()]
        )
        row = {
            "sample_id": s.sample_id,
            "split": split,
            "metrics_at_primary_threshold": m,
            "foreground_prevalence_gt": float(gt.mean()),
            "foreground_prevalence_pred": float((prob >= PRIMARY_THRESHOLD).mean()),
            "image_meta": img_meta,
            **object_counts(gt, (prob >= PRIMARY_THRESHOLD).astype(np.uint8)),
        }
        per_image.append(row)
        if save_gallery:
            render_test_gallery(s.sample_id, img_u8, gt, prob, PRIMARY_THRESHOLD, gallery_dir)

    duration = time.perf_counter() - t0
    micro = micro_metrics_from_scenes(probs, masks, PRIMARY_THRESHOLD)
    macro = macro_image_metrics(probs, masks, PRIMARY_THRESHOLD)
    y_true = np.concatenate([g.ravel() for g in masks])
    y_prob = np.concatenate([p.ravel() for p in probs])
    pr_p, pr_r, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = float(auc(pr_r, pr_p))

    sweep = []
    for thr in THRESHOLDS:
        sweep.append({"threshold": thr, **micro_metrics_from_scenes(probs, masks, thr), **macro_image_metrics(probs, masks, thr)})

    return {
        "split": split,
        "n_images": len(samples),
        "duration_s": round(duration, 2),
        "micro_at_0_50": {**micro, "pr_auc": pr_auc},
        "macro_at_0_50": macro,
        "per_image": per_image,
        "threshold_sweep_diagnostic": sweep,
        "prob_maps_stored": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overlap", type=int, default=64)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = default_checkpoint_path(ROOT)
    if sha256_file(ckpt) != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint SHA256 mismatch")

    root = args.dataset_root or default_dataset_root()
    if not (root / "splits" / "test.csv").is_file():
        raise SystemExit(f"dataset missing at {root}")

    write_provenance_manifest(root, OUT_DIR / "dataset_provenance.json", ZIP_MD5)
    audit = compatibility_audit(root, max_n=55)
    (OUT_DIR / "input_compatibility_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not audit["decision"]["sos_adapter_compatible"]:
        (OUT_DIR / "phase014_summary.json").write_text(
            json.dumps(
                {
                    "status": "INCOMPATIBLE_INPUT",
                    "audit": audit,
                    "quantitative_evaluation": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("INCOMPATIBLE — stopping quantitative eval")
        return 2

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model, model_meta = load_sos_vv_model(ckpt, device=device)

    # Val: adapter smoke only (not reported as generalisation)
    val_out = evaluate_split(model, device, root, "val", save_gallery=False)

    # Primary: official test (all 22)
    test_out = evaluate_split(model, device, root, "test", save_gallery=True)

    baseline_path = root / "pipeline_comparison.csv"
    baselines = []
    if baseline_path.is_file():
        with baseline_path.open(newline="", encoding="utf-8") as f:
            baselines = list(csv.DictReader(f))

    summary = {
        "phase": "0.14",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "EXTERNAL_CANTARELL_TEST",
        "internal_sos_reference_dice_0_5_micro": 0.7822,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "model": model_meta,
        "tiling": {"tile_size": 256, "overlap": args.overlap, "stitch": "mean of overlapping tile probabilities"},
        "input_decision": audit["decision"],
        "adapter_val_smoke_only": {
            "purpose": "tiling + I/O check only — not generalisation evidence",
            "micro_dice_0_5": val_out["micro_at_0_50"].get("dice"),
            "n": val_out["n_images"],
        },
        "primary_test_n22": {
            "warning_small_sample": "Official test split contains only 22 tiles — interpret confidence intervals cautiously.",
            "micro_at_0_50": test_out["micro_at_0_50"],
            "macro_at_0_50": test_out["macro_at_0_50"],
            "per_image": test_out["per_image"],
            "threshold_sweep_diagnostic_on_test": test_out["threshold_sweep_diagnostic"],
        },
        "published_baselines_test_split": [b for b in baselines if b.get("scope") == "test_split"],
        "verdict": {
            "geographic_transfer_to_cantarell": "See micro Dice/IoU vs dataset TinyUNet baseline on same 22 tiles",
            "production_ready": False,
            "distinct_from_internal_sos_val": True,
        },
        "limitations": [
            "Input is dataset RGB PNG (identical channels), not SOS DeepSAR patch distribution",
            "800x600 tiled inference vs 256x256 native SOS training patches",
            "22-image test — high variance",
            "Threshold sweep on test is diagnostic only",
        ],
    }

    (OUT_DIR / "phase014_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_DIR / "test_threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(test_out["threshold_sweep_diagnostic"][0].keys()))
        w.writeheader()
        w.writerows(test_out["threshold_sweep_diagnostic"])

    print(json.dumps({"test_micro_dice": test_out["micro_at_0_50"]["dice"], "test_micro_iou": test_out["micro_at_0_50"]["iou"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
