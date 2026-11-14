"""
ML V3 Phase 0.17 — Recall optimisation diagnostics (CPU, no training).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.external.cantarell2020 import default_dataset_root, load_mask_binary, load_sar_uint8_vv, load_split
from ml.evaluation.external.cantarell_recall_analysis import (
    category_histogram,
    classify_slick_morphology,
    metrics_at_threshold,
    render_diagnostic_panel,
    select_operating_profiles,
    thin_line_stitch_audit,
)
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.inference.cantarell_v3 import (
    CHECKPOINT_SHA256,
    MODEL_ID,
    default_checkpoint_path,
    load_cantarell_v3_model,
    sha256_file,
)
from ml.inference.sos_vv import CHECKPOINT_SHA256 as SOS_SHA, default_checkpoint_path as sos_ckpt_path, load_sos_vv_model

EXP_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0"
OUT_DIR = EXP_DIR / "phase017_recall_optimization"
V3_CKPT = default_checkpoint_path(ROOT)
SOS_CKPT = sos_ckpt_path(ROOT)

VAL_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
PRIMARY = 0.50


def build_release_manifest() -> Dict[str, Any]:
    state = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
    cfg = state.get("config") or {}
    return {
        "phase": "0.17",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "checkpoint_path": str(V3_CKPT.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(V3_CKPT),
        "expected_sha256": CHECKPOINT_SHA256,
        "sha_verified": sha256_file(V3_CKPT).lower() == CHECKPOINT_SHA256.lower(),
        "selected_epoch_0based": int(state.get("epoch", 14)),
        "selected_epoch_1based": int(state.get("epoch", 14)) + 1,
        "val_metrics_at_selection": state.get("val_metrics", {}),
        "architecture": cfg.get("model"),
        "mask_policy": "positive_if_gt0_v1",
        "preprocessing": cfg.get("evaluation_scope"),
        "init_provenance": state.get("init_provenance"),
        "optimizer_state_stored": "optimizer" in state,
        "immutable": True,
        "do_not_retrain_overwrite": True,
    }


def run_split_probs(model, samples, device) -> tuple:
    probs, gts, imgs, ids = [], [], [], []
    for s in samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        probs.append(prob)
        gts.append(gt)
        imgs.append(img)
        ids.append(s.sample_id)
    return probs, gts, imgs, ids


def write_dashboard_index(rows: List[Dict[str, Any]], out_path: Path) -> None:
    html = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 0.17 V3 diagnostics</title>",
        "<style>body{font-family:sans-serif;margin:1em} .card{border:1px solid #ccc;margin:8px;padding:8px}",
        ".tags{color:#066}</style></head><body>",
        "<h1>EXPERIMENTAL — Cantarell V3 validation diagnostics</h1>",
        "<p>Filter via browser search. Tags: small_slick, thin_elongated, low_pixel_recall, …</p>",
        "<div id='list'>",
    ]
    for r in rows:
        html.append(
            f"<div class='card'><b>{r['sample_id']}</b> "
            f"Dice={r.get('dice',0):.3f} Rec={r.get('pixel_recall',0):.3f} "
            f"<span class='tags'>{', '.join(r.get('tags',[]))}</span><br/>"
            f"<img src='gallery/{r['sample_id']}.png' width='480'/></div>"
        )
    html.append("</div></body></html>")
    out_path.write_text("\n".join(html), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    root = args.dataset_root or default_dataset_root()
    device = torch.device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = build_release_manifest()
    (OUT_DIR / "v3_release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "artifacts" / "ml_v3").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "ml_v3" / "cantarell_v3_release_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    v3_model, v3_meta = load_cantarell_v3_model(V3_CKPT, device=device)
    sos_model, _ = load_sos_vv_model(SOS_CKPT, device=device)
    val_samples = load_split(root, "val")

    v3_val = evaluate_scenes(v3_model, val_samples, device, threshold=PRIMARY)
    sos_val = evaluate_scenes(sos_model, val_samples, device, threshold=PRIMARY)
    v3_probs, v3_gts, v3_imgs, v3_ids = run_split_probs(v3_model, val_samples, device)

    sweep = [metrics_at_threshold(v3_probs, v3_gts, t) for t in VAL_THRESHOLDS]
    profiles = select_operating_profiles(sweep)

    per_image_analysis: List[Dict[str, Any]] = []
    gallery_rows: List[Dict[str, Any]] = []
    gal_dir = OUT_DIR / "gallery"
    for s, img, gt, prob in zip(val_samples, v3_imgs, v3_gts, v3_probs):
        morph = classify_slick_morphology(gt, img, prob, threshold=PRIMARY)
        pred = (prob >= PRIMARY).astype(np.uint8)
        from ml.evaluation.metrics import pixel_metrics_from_counts, confusion_counts

        c = confusion_counts(gt, pred)
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        row = {"sample_id": s.sample_id, "dice": m["dice"], **morph}
        per_image_analysis.append(row)
        render_diagnostic_panel(gal_dir / f"{s.sample_id}.png", img, gt, prob, PRIMARY, title=s.sample_id)
        gallery_rows.append(row)

    thin_json = category_histogram(per_image_analysis)
    stitch = thin_line_stitch_audit()

    with (OUT_DIR / "validation_metrics_v3.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(v3_val["per_image"][0].keys()))
        w.writeheader()
        w.writerows(v3_val["per_image"])
    with (OUT_DIR / "validation_metrics_zeroshot_sos.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sos_val["per_image"][0].keys()))
        w.writeheader()
        w.writerows(sos_val["per_image"])
    with (OUT_DIR / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
        w.writeheader()
        w.writerows(sweep)

    (OUT_DIR / "plots").mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r["recall"] for r in sweep], [r["precision"] for r in sweep], "o-")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title("V3 validation PR (threshold sweep)")
        fig.savefig(OUT_DIR / "plots" / "pr_curve_val.png", dpi=110)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([r["threshold"] for r in sweep], [r["dice"] for r in sweep], label="dice")
        ax.plot([r["threshold"] for r in sweep], [r["recall"] for r in sweep], label="recall")
        ax.plot([r["threshold"] for r in sweep], [r["precision"] for r in sweep], label="precision")
        ax.axvline(0.5, color="gray", ls="--", label="frozen 0.50")
        ax.legend()
        ax.set_xlabel("threshold")
        fig.savefig(OUT_DIR / "plots" / "threshold_performance_val.png", dpi=110)
        plt.close(fig)
    except ImportError:
        pass

    write_dashboard_index(gallery_rows, OUT_DIR / "dashboard.html")

    test_ref_path = EXP_DIR / "phase016_test_results.json"
    test_ref = json.loads(test_ref_path.read_text(encoding="utf-8")) if test_ref_path.is_file() else {}

    summary = {
        "phase": "0.17",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "release_manifest": manifest,
        "sos_init_sha_verified": sha256_file(SOS_CKPT).lower() == SOS_SHA.lower(),
        "validation_n43_at_0_50": {
            "v3_finetuned": v3_val["micro"],
            "v3_macro_dice": v3_val["macro_dice"],
            "zeroshot_sos": sos_val["micro"],
            "zeroshot_macro_dice": sos_val["macro_dice"],
        },
        "threshold_sweep": sweep,
        "operating_profiles": profiles,
        "thin_sparse_analysis": thin_json,
        "per_image_error_analysis": per_image_analysis,
        "tiling_thin_line_audit": stitch,
        "phase_0_16_test_frozen_reference": test_ref.get("test_metrics", {}).get("micro"),
        "no_test_tuning": True,
        "no_gpu_training": True,
    }
    (OUT_DIR / "phase017_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "error_analysis.json").write_text(json.dumps(per_image_analysis, indent=2), encoding="utf-8")
    (OUT_DIR / "thin_slick_analysis.json").write_text(json.dumps(thin_json, indent=2), encoding="utf-8")

    print(json.dumps({"v3_val_dice": v3_val["micro"]["dice"], "sos_val_dice": sos_val["micro"]["dice"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
