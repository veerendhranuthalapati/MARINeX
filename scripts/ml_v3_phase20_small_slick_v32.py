"""
ML V3.2 Phase 0.20 — controlled small-slick optimisation (stratified sampler + LR 5e-6).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.external.cantarell_slick_components import audit_train_split
from ml.data.external.cantarell_tiles import (
    V32_MIX_KEYS,
    analyze_weighted_distribution,
    build_train_tile_index,
    compute_sampler_weights_v32,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_split
from ml.evaluation.external.cantarell_recall_analysis import classify_slick_morphology, render_paired_v3_v31_panel
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.cantarell_strata_metrics import evaluate_with_strata
from ml.evaluation.external.cantarell2020 import load_mask_binary, load_sar_uint8_vv
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path, load_cantarell_v3_model, sha256_file

V3_CKPT = default_checkpoint_path(ROOT)
EXP_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v32"
OUT_ANALYSIS = EXP_DIR / "phase020_training"
REPORT = ROOT / "docs" / "ML_V3_PHASE020_TRAINING_REPORT.md"

LR = 5e-6
PATIENCE = 8
MAX_EPOCHS = 20
PRIMARY = 0.50
TARGET_MIX = {"natural": 0.70, "small": 0.15, "thin": 0.10, "hard_negative": 0.05}


def _phase16():
    path = ROOT / "scripts" / "ml_v3_phase16_cantarell_finetune.py"
    spec = importlib.util.spec_from_file_location("p16", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def verify_v3_init() -> Dict[str, Any]:
    sh = sha256_file(V3_CKPT)
    return {
        "path": str(V3_CKPT),
        "sha256": sh,
        "verified": sh.lower() == V3_SHA.lower(),
        "source": "cantarell_v3 release manifest (checkpoint_best.pt epoch 15)",
    }


def run_val_compare(ckpt: Path, thresholds: Dict[str, Any], root: Path, device: torch.device) -> Dict[str, Any]:
    val = load_split(root, "val")
    v3_model, _ = load_cantarell_v3_model(V3_CKPT, device=device)
    v32_model, _ = load_cantarell_v3_model(ckpt, device=device, verify_sha=False)
    v3_ev = evaluate_scenes(v3_model, val, device, threshold=PRIMARY)
    v32_ev = evaluate_scenes(v32_model, val, device, threshold=PRIMARY)
    v3_st = evaluate_with_strata(v3_model, val, device, thresholds, threshold=PRIMARY)
    v32_st = evaluate_with_strata(v32_model, val, device, thresholds, threshold=PRIMARY)
    return {
        "v3_frozen": v3_ev,
        "v32_best": v32_ev,
        "v3_strata": v3_st,
        "v32_strata": v32_st,
    }


def _decision(v3m: Dict[str, float], m: Dict[str, float]) -> str:
    if m["dice"] > v3m["dice"] + 0.01 and m["precision"] >= v3m["precision"] - 0.03:
        return "GO — V3.2 becomes candidate champion (Dice up, precision acceptable)"
    if m["dice"] >= v3m["dice"] - 0.01 and m["recall"] > v3m["recall"] + 0.02 and m["precision"] >= v3m["precision"] - 0.05:
        return "CONDITIONAL — small recall gain without Dice regression; review FP before freeze"
    return "NO-GO — retain V3 champion"


def write_report(summary: Dict[str, Any]) -> None:
    cmp = summary.get("validation_compare")
    v3m = cmp["v3_frozen"]["micro"] if cmp else {}
    m = cmp["v32_best"]["micro"] if cmp else {}
    dist = summary["sampler_design"]["distribution"]
    target = TARGET_MIX
    lines = [
        "# ML V3.2 Phase 0.20 — Controlled small-slick optimisation",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Initial checkpoint",
        "",
        f"- V3 epoch-15: `{summary['v3_init']['path']}`",
        f"- SHA256: `{summary['v3_init']['sha256']}` (verified={summary['v3_init']['verified']})",
        f"- V3.2 best SHA: `{summary.get('v32_checkpoint_sha', 'PENDING')}`",
        "",
        "## Stratified sampler (no fg_boost stacking)",
        "",
        "| Category | Target | Expected weight mass | Simulated epoch |",
        "|----------|-------:|---------------------:|----------------:|",
    ]
    exp = dist.get("bucket_fraction_expected", {})
    sim = dist.get("bucket_fraction_simulated", {})
    for k in V32_MIX_KEYS:
        lines.append(f"| {k} | {target.get(k, 0):.0%} | {exp.get(k, 0):.1%} | {sim.get(k, 0):.1%} |")
    lines.extend(
        [
            "",
            f"- Category counts (tiles): `{json.dumps(summary['sampler_design']['category_tile_counts'])}`",
            f"- Max per-image draw cap mass: **{summary['sampler_design'].get('max_image_weight_fraction')}**",
            f"- Epoch draw logs: `sampler_epoch_proportions.jsonl`",
            "",
            "## Training",
            "",
            f"- LR: **{LR}** | patience: **{PATIENCE}** | selection: val micro-Dice @0.50",
            f"- Status: {summary.get('training', {}).get('status')}",
            f"- Best epoch: {summary.get('training', {}).get('best_epoch')}",
            f"- Thermal: {summary.get('training', {}).get('watcher_stats')}",
            "",
        ]
    )
    if cmp:
        lines.extend(
            [
                "## Validation vs V3 @ 0.50 (43 images)",
                "",
                "| Metric | V3 | V3.2 |",
                "|--------|-----|------|",
                f"| Micro Dice | {v3m['dice']:.4f} | {m['dice']:.4f} |",
                f"| Macro Dice | {cmp['v3_frozen']['macro_dice']:.4f} | {cmp['v32_best']['macro_dice']:.4f} |",
                f"| IoU | {v3m['iou']:.4f} | {m['iou']:.4f} |",
                f"| Precision | {v3m['precision']:.4f} | {m['precision']:.4f} |",
                f"| Recall | {v3m['recall']:.4f} | {m['recall']:.4f} |",
                f"| PR-AUC | {v3m.get('pr_auc', 0):.4f} | {m.get('pr_auc', 0):.4f} |",
                f"| FP pixels | {v3m['fp_pixels']:,.0f} | {m['fp_pixels']:,.0f} |",
                f"| FN pixels | {v3m['fn_pixels']:,.0f} | {m['fn_pixels']:,.0f} |",
                f"| Pred FG % | {cmp['v3_frozen']['mean_pred_fg_fraction']:.4f} | {cmp['v32_best']['mean_pred_fg_fraction']:.4f} |",
                "",
                "## Decision",
                "",
                summary.get("decision", "PENDING"),
                "",
                "_22-image locked test not used._",
            ]
        )
    else:
        lines.append("_Training not complete — run with `--train`._")
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--skip-launch-wait", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = args.dataset_root or default_dataset_root()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ANALYSIS.mkdir(parents=True, exist_ok=True)

    v3init = verify_v3_init()
    if not v3init["verified"]:
        print("V3 SHA mismatch — abort")
        return 1

    audit = audit_train_split(root)
    thresholds = audit["thresholds_train_only"]
    train_samples = load_split(root, "train")
    tile_index = build_train_tile_index(train_samples)
    sid_map = {s.sample_id: s for s in train_samples}
    w_v32, meta = compute_sampler_weights_v32(tile_index, sid_map, thresholds)
    cat_counts = {k: 0 for k in V32_MIX_KEYS}
    for m in meta:
        cat_counts[m["sampling_category"]] += 1
    dist = analyze_weighted_distribution(w_v32, meta, label="v32_stratified")
    design = {
        "target_mix": TARGET_MIX,
        "category_tile_counts": cat_counts,
        "distribution": dist,
        "max_image_weight_fraction": 0.045,
        "max_tile_weight_mult": 3.0,
        "no_fg_boost": True,
    }
    (OUT_ANALYSIS / "sampler_design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    with (OUT_ANALYSIS / "sampler_tile_registry.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(
            f,
            fieldnames=[
                "tile_idx",
                "sample_id",
                "sampling_category",
                "has_fg",
                "n_small",
                "n_thin",
                "weight",
                "window_y0",
                "window_x0",
            ],
        )
        wcsv.writeheader()
        for row in meta:
            wcsv.writerow({k: row.get(k) for k in wcsv.fieldnames})

    categories = [m["sampling_category"] for m in meta]
    training: Dict[str, Any] = {"status": "not_run"}
    if args.train and not args.eval_only:
        p16 = _phase16()
        from ml.utils.gpu_safety import (
            GpuSafetyWatcher,
            THERMAL_EXIT_CODE,
            ThermalEmergency,
            assert_training_allowed,
            load_policy,
            wait_temp_stable,
        )

        try:
            assert_training_allowed()
        except SystemExit:
            return THERMAL_EXIT_CODE
        if not torch.cuda.is_available():
            print("CUDA required")
            return 2
        pol = load_policy()
        events = EXP_DIR / "thermal_events.jsonl"
        if not args.resume and not args.skip_launch_wait:
            try:
                wait_temp_stable(pol, events_path=events)
            except ThermalEmergency as e:
                print("Launch abort", e)
                return THERMAL_EXIT_CODE
        device = torch.device("cuda")
        watcher = GpuSafetyWatcher(pol, events_path=events)
        training = p16.run_training(
            root,
            device,
            resume=args.resume,
            max_epochs=MAX_EPOCHS,
            max_steps=None,
            augment=True,
            watcher=watcher,
            exp_dir=EXP_DIR,
            init_ckpt=V3_CKPT,
            init_sha=V3_SHA,
            loss_mode="bce_dice",
            experiment_id="CANTARELL_SOS_SMALL_SLICK_V32",
            sampler_weights=w_v32,
            sampler_profile="v32_stratified_mixer",
            sampler_category_by_tile=categories,
            lr=LR,
            patience=PATIENCE,
            extra_config={
                "change_from_v3": ["sampler_v32_stratified", "lr_5e-6"],
                "sampler_target_mix": TARGET_MIX,
                "v32_thresholds_train": thresholds,
                "no_fg_boost": True,
            },
        )
    elif (EXP_DIR / "training_result.json").is_file():
        training = json.loads((EXP_DIR / "training_result.json").read_text(encoding="utf-8"))

    ckpt = EXP_DIR / "checkpoints" / "checkpoint_best.pt"
    if not ckpt.is_file():
        summary = {"v3_init": v3init, "sampler_design": design, "training": training, "decision": "PENDING"}
        (OUT_ANALYSIS / "phase020_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_report(summary)
        print("No checkpoint — run with --train")
        return 0

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    val_cmp = run_val_compare(ckpt, thresholds, root, device)
    v32_sha = sha256_file(ckpt)
    decision = _decision(val_cmp["v3_frozen"]["micro"], val_cmp["v32_best"]["micro"])

    # Paired gallery (subset)
    gal = OUT_ANALYSIS / "gallery_paired"
    v3_model, _ = load_cantarell_v3_model(V3_CKPT, device=device)
    v32_model, _ = load_cantarell_v3_model(ckpt, device=device, verify_sha=False)
    for s in load_split(root, "val")[:12]:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        p3 = infer_scene_prob(v3_model, img, device)
        p32 = infer_scene_prob(v32_model, img, device)
        render_paired_v3_v31_panel(gal / f"{s.sample_id}.png", img, gt, p3, p32, PRIMARY, title=f"V3 vs V3.2 {s.sample_id}")

    summary = {
        "phase": "0.20",
        "v3_init": v3init,
        "sampler_design": design,
        "training": training,
        "validation_compare": val_cmp,
        "v32_checkpoint_sha": v32_sha,
        "decision": decision,
    }
    (OUT_ANALYSIS / "phase020_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary)
    print(json.dumps({"decision": decision, "v32_val_dice": val_cmp["v32_best"]["micro"]["dice"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
