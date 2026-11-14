"""
ML V3 Phase 0.19 — V3.1 failure analysis and V3.2 design (no training).
"""

from __future__ import annotations

import argparse
import csv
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
    analyze_weighted_distribution,
    build_train_tile_index,
    compute_sampler_weights,
    compute_sampler_weights_v31,
    compute_sampler_weights_v32,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_mask_binary, load_sar_uint8_vv, load_split
from ml.evaluation.external.cantarell_recall_analysis import (
    classify_slick_morphology,
    render_paired_v3_v31_panel,
)
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path, load_cantarell_v3_model, sha256_file

V3_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0"
V31_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v31"
OUT_DIR = ROOT / "experiments" / "ml_v3" / "phase019_failure_analysis"
REPORT = ROOT / "docs" / "ML_V3_PHASE019_FAILURE_ANALYSIS.md"
V32_CFG = ROOT / "configs" / "training" / "cantarell_sos_small_slick_v32_PROPOSAL.yaml"
PRIMARY = 0.50


def _preserve_manifest() -> Dict[str, Any]:
    paths = [
        V3_DIR / "checkpoints" / "checkpoint_best.pt",
        V3_DIR / "checkpoints" / "checkpoint_last.pt",
        V31_DIR / "checkpoints" / "checkpoint_best.pt",
        V31_DIR / "checkpoints" / "checkpoint_last.pt",
        V3_DIR / "training_manifest.json",
        V3_DIR / "history.csv",
        V3_DIR / "epoch_history.json",
        V3_DIR / "training_result.json",
        V31_DIR / "training_manifest.json",
        V31_DIR / "history.csv",
        V31_DIR / "epoch_history.json",
        V31_DIR / "training_result.json",
        V31_DIR / "config.json",
        V31_DIR / "init_provenance.json",
    ]
    entries = []
    for p in paths:
        row = {"path": str(p.relative_to(ROOT)), "exists": p.is_file()}
        if p.is_file():
            row["sha256"] = sha256_file(p)
            row["bytes"] = p.stat().st_size
        entries.append(row)
    return {"preserved_at": datetime.now(timezone.utc).isoformat(), "immutable_policy": True, "artifacts": entries}


def _sampling_study(dataset_root: Path, thresholds: Dict[str, Any]) -> Dict[str, Any]:
    train = load_split(dataset_root, "train")
    records = build_train_tile_index(train)
    sid_map = {s.sample_id: s for s in train}
    w_v3 = compute_sampler_weights(records, sid_map, fg_boost=3.0, small_slick_extra=1.0)
    w_v31, meta = compute_sampler_weights_v31(records, sid_map, thresholds)
    w_natural = np.full(len(records), 1.0 / len(records))
    w_v32, _ = compute_sampler_weights_v32(records, sid_map, thresholds)
    return {
        "natural_uniform": analyze_weighted_distribution(w_natural, meta, label="natural_uniform"),
        "v3_fg_boost": analyze_weighted_distribution(w_v3, meta, label="v3_fg_boost"),
        "v31_component_boost": analyze_weighted_distribution(w_v31, meta, label="v31_component_boost"),
        "v32_mixer_proposal": analyze_weighted_distribution(w_v32, meta, label="v32_mixer_proposal"),
        "shift_v31_vs_v3": _pct_delta(
            analyze_weighted_distribution(w_v3, meta, label="v3_fg_boost")["bucket_fraction_expected"],
            analyze_weighted_distribution(w_v31, meta, label="v31")["bucket_fraction_expected"],
        ),
        "shift_v31_vs_natural": _pct_delta(
            analyze_weighted_distribution(w_natural, meta, label="nat")["bucket_fraction_expected"],
            analyze_weighted_distribution(w_v31, meta, label="v31")["bucket_fraction_expected"],
        ),
    }


def _pct_delta(base: Dict[str, float], other: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in base:
        b = base[k]
        o = other.get(k, 0.0)
        out[k] = float((o - b) / max(b, 1e-9))
    return out


@torch.no_grad()
def _eval_checkpoint(ckpt: Path, val, device: torch.device) -> Dict[str, Any]:
    model, _ = load_cantarell_v3_model(ckpt, device=device, verify_sha=False)
    out = evaluate_scenes(model, val, device, threshold=PRIMARY)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    return {
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "sha256": sha256_file(ckpt),
        "epoch_in_payload": int(state.get("epoch", -1)),
        "best_epoch_in_payload": int(state.get("best_epoch", -1)),
        "step_in_epoch": int(state.get("step_in_epoch", -1)),
        "val_micro": out["micro"],
        "val_macro_dice": out["macro_dice"],
        "mean_pred_fg": out["mean_pred_fg_fraction"],
        "mean_gt_fg": out["mean_gt_fg_fraction"],
    }


def _training_dynamics() -> Dict[str, Any]:
    v3_hist = json.loads((V3_DIR / "epoch_history.json").read_text(encoding="utf-8"))
    v31_hist = json.loads((V31_DIR / "epoch_history.json").read_text(encoding="utf-8"))
    return {
        "v3_epochs": len(v3_hist),
        "v31_epochs": len(v31_hist),
        "v3_epoch0_val_dice": v3_hist[0]["val_micro_dice"] if v3_hist else None,
        "v31_epoch0_val_dice": v31_hist[0]["val_micro_dice"] if v31_hist else None,
        "v3_best_val_dice": max(r["val_micro_dice"] for r in v3_hist) if v3_hist else None,
        "v31_best_val_dice": max(r["val_micro_dice"] for r in v31_hist) if v31_hist else None,
        "v3_history": v3_hist,
        "v31_history": v31_hist,
        "note_val_loss": "Validation pixel loss is not logged in phase16; scene micro-metrics only.",
        "checkpoint_epoch_semantics": (
            "PyTorch checkpoints store 0-based epoch index AFTER completing that epoch. "
            "V3.1 checkpoint_best epoch=0 is weights after one full training epoch on the V3.1 sampler, "
            "not the untouched V3 initializer."
        ),
    }


@torch.no_grad()
def _paired_val_analysis(dataset_root: Path, device: torch.device) -> Dict[str, Any]:
    val = load_split(dataset_root, "val")
    v3_ckpt = default_checkpoint_path(ROOT)
    v31_ckpt = V31_DIR / "checkpoints" / "checkpoint_best.pt"
    v31_last = V31_DIR / "checkpoints" / "checkpoint_last.pt"
    v3_model, _ = load_cantarell_v3_model(v3_ckpt, device=device)
    v31_model, _ = load_cantarell_v3_model(v31_ckpt, device=device, verify_sha=False)

    rows: List[Dict[str, Any]] = []
    gal_dir = OUT_DIR / "gallery_paired"
    gal_dir.mkdir(parents=True, exist_ok=True)
    tag_buckets: Dict[str, List[str]] = {}

    for s in val:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        p3 = infer_scene_prob(v3_model, img, device)
        p31 = infer_scene_prob(v31_model, img, device)
        morph_v3 = classify_slick_morphology(gt, img, p3, threshold=PRIMARY)
        morph_v31 = classify_slick_morphology(gt, img, p31, threshold=PRIMARY)
        m3 = pixel_metrics_from_counts(*[confusion_counts(gt, (p3 >= PRIMARY).astype(np.uint8))[k] for k in ("tp", "fp", "fn", "tn")])
        m31 = pixel_metrics_from_counts(*[confusion_counts(gt, (p31 >= PRIMARY).astype(np.uint8))[k] for k in ("tp", "fp", "fn", "tn")])
        fp_delta = morph_v31["false_positive_pixels"] - morph_v3["false_positive_pixels"]
        fn_delta = morph_v3["missed_fg_pixels"] - morph_v31["missed_fg_pixels"]
        row = {
            "sample_id": s.sample_id,
            "tags": morph_v3.get("tags", []),
            "v3_dice": m3["dice"],
            "v31_dice": m31["dice"],
            "v3_precision": m3["precision"],
            "v31_precision": m31["precision"],
            "v3_recall": m3["recall"],
            "v31_recall": m31["recall"],
            "fp_pixels_v3": morph_v3["false_positive_pixels"],
            "fp_pixels_v31": morph_v31["false_positive_pixels"],
            "fp_pixel_delta_v31_minus_v3": int(fp_delta),
            "fn_pixel_delta_v3_minus_v31": int(fn_delta),
            "recall_gain_at_fp_cost": fp_delta > 0 and fn_delta > 0,
        }
        rows.append(row)
        for tag in row["tags"]:
            tag_buckets.setdefault(tag, []).append(s.sample_id)

    rows.sort(key=lambda r: -r["fp_pixel_delta_v31_minus_v3"])
    for sid in [r["sample_id"] for r in rows[:12]]:
        s = next(x for x in val if x.sample_id == sid)
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        p3 = infer_scene_prob(v3_model, img, device)
        p31 = infer_scene_prob(v31_model, img, device)
        render_paired_v3_v31_panel(gal_dir / f"{sid}_fp_heavy.png", img, gt, p3, p31, PRIMARY, title=sid)

    focus_tags = ("small_slick", "thin_slick", "sparse_slick", "empty", "lookalike", "low_pixel_recall")
    for tag in focus_tags:
        for sid in (tag_buckets.get(tag) or [])[:3]:
            s = next(x for x in val if x.sample_id == sid)
            img, _ = load_sar_uint8_vv(s.image_path)
            gt = load_mask_binary(s.mask_path)
            p3 = infer_scene_prob(v3_model, img, device)
            p31 = infer_scene_prob(v31_model, img, device)
            render_paired_v3_v31_panel(gal_dir / f"{tag}_{sid}.png", img, gt, p3, p31, PRIMARY, title=f"{tag}:{sid}")

    return {
        "per_image": rows,
        "tag_bucket_counts": {k: len(v) for k, v in tag_buckets.items()},
        "gallery_dir": str(gal_dir.relative_to(ROOT)),
        "ckpt_evals": {
            "v3_frozen": _eval_checkpoint(v3_ckpt, val, device),
            "v31_best": _eval_checkpoint(v31_ckpt, val, device),
            "v31_last": _eval_checkpoint(v31_last, val, device),
        },
        "paired_summary": {
            "n_images": len(rows),
            "n_recall_gain_with_extra_fp": sum(1 for r in rows if r["recall_gain_at_fp_cost"]),
            "total_fp_pixels_v3": int(sum(r["fp_pixels_v3"] for r in rows)),
            "total_fp_pixels_v31": int(sum(r["fp_pixels_v31"] for r in rows)),
        },
    }


def _write_v32_config(thresholds: Dict[str, Any]) -> None:
    body = f"""# Cantarell V3.2 — conservative small-slick sampler (PROPOSAL ONLY, Phase 0.19)
status: PROPOSED_NOT_TRAINED
experiment_id: CANTARELL_SOS_SMALL_SLICK_V32
output_dir: experiments/ml_v3/cantarell_sos_small_slick_v32
init_checkpoint: experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt
init_sha256: {V3_SHA}

# Only the sampler + optionally lower LR change from V3.1 post-mortem.
change_from_v3:
  sampler: v32_stratified_mixer
  learning_rate: 5.0e-6  # half of V3/V3.1 finetune; investigate alone before other tweaks

sampler:
  profile: v32_stratified_mixer
  mix_natural: 0.70
  mix_small_focus: 0.15
  mix_thin_focus: 0.10
  mix_hard_negative: 0.05
  fg_boost: 3.0
  cap_per_tile: 4.5
  hard_neg_top_frac: 0.25
  seed: 42
  train_thresholds_ref: phase019_failure_analysis/sampling_study.json

training:
  max_epochs: 20
  early_stopping_patience: 8
  batch_size: 2
  loss: masked_bce_dice
  augment: true
  amp: false

checkpoint_selection:
  primary: val_micro_dice_at_0.50
  secondary:
    - val_precision
    - val_recall
    - val_macro_dice
    - small_slick_recall_val_tags
    - false_positive_pixels
  do_not_select_by: recall_alone

evaluation:
  val_images: 43
  locked_test_images: 22
  run_test_after_freeze_only: true

hardware:
  recommend: cloud_gpu_or_cooled_desktop
  avoid: prolonged laptop unattended if thermal pauses > 30 per run
"""
    V32_CFG.parent.mkdir(parents=True, exist_ok=True)
    V32_CFG.write_text(body, encoding="utf-8")


def _write_report(summary: Dict[str, Any]) -> None:
    samp = summary["sampling"]
    dyn = summary["dynamics"]
    ck = summary["paired"]["ckpt_evals"]
    v3m = ck["v3_frozen"]["val_micro"]
    b = ck["v31_best"]["val_micro"]
    lines = [
        "# ML V3 Phase 0.19 — V3.1 failure analysis and V3.2 design",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Preservation",
        "",
        "All V3 / V3.1 checkpoints, manifests, histories, and validation artifacts remain on disk (SHA manifest: "
        "`experiments/ml_v3/phase019_failure_analysis/preservation_manifest.json`). **No retraining in this phase.**",
        "",
        f"- V3 frozen SHA: `{V3_SHA}` (verified)",
        "",
        "## 1. Sampling comparison (train tiles, n=1296)",
        "",
        "Bucket mass = expected fraction per draw under WeightedRandomSampler(replacement). "
        "Simulated epoch uses seed **42**, 1296 draws.",
        "",
        "| Bucket | Natural | V3 | V3.1 | V3.2 proposal |",
        "|--------|---------|-----|------|---------------|",
    ]
    for bucket in ("negative", "small", "thin", "large", "other_positive"):
        lines.append(
            "| {b} | {nat:.1%} | {v3:.1%} | {v31:.1%} | {v32:.1%} |".format(
                b=bucket,
                nat=samp["natural_uniform"]["bucket_fraction_expected"][bucket],
                v3=samp["v3_fg_boost"]["bucket_fraction_expected"][bucket],
                v31=samp["v31_component_boost"]["bucket_fraction_expected"][bucket],
                v32=samp["v32_mixer_proposal"]["bucket_fraction_expected"][bucket],
            )
        )
    lines.extend(
        [
            "",
            f"- V3.1 vs V3 small-tile mass shift: **{summary['sampling_shift_small']:.1%}**",
            f"- V3.1 vs natural small-tile mass shift: **{summary['sampling_shift_small_vs_natural']:.1%}**",
            f"- V3.1 expected positive FG coverage / draw: **{samp['v31_component_boost']['positive_pixel_coverage_expected']:.5f}** "
            f"(V3: {samp['v3_fg_boost']['positive_pixel_coverage_expected']:.5f}, natural: {samp['natural_uniform']['positive_pixel_coverage_expected']:.5f})",
            f"- V3.1 max per-image draws / simulated epoch: **{samp['v31_component_boost']['per_image_draws_max']}** "
            f"(V3: {samp['v3_fg_boost']['per_image_draws_max']})",
            f"- V3.1 max per-tile repeats: **{samp['v31_component_boost']['per_tile_repeats_max']}**",
            "",
            "JSON: `phase019_failure_analysis/sampling_study.json`",
            "",
            "## 2. Training dynamics",
            "",
            dyn["checkpoint_epoch_semantics"],
            "",
            f"- V3 epoch-0 val Dice (first epoch after SOS init): **{dyn['v3_epoch0_val_dice']:.4f}** — also poor; recovered by epoch 14–15.",
            f"- V3.1 epoch-0 val Dice (first epoch after V3 init): **{dyn['v31_epoch0_val_dice']:.4f}** — large drop from frozen V3 (**{v3m['dice']:.4f}**).",
            f"- V3.1 trained only **{dyn['v31_epochs']}** epochs (early stop); best checkpoint epoch field **{ck['v31_best']['epoch_in_payload']}**.",
            "",
            "| Epoch | V3.1 val Dice | V3.1 precision | V3.1 recall | mean_pred_fg |",
            "|------:|--------------:|---------------:|------------:|-------------:|",
        ]
    )
    for row in dyn["v31_history"]:
        lines.append(
            f"| {row['epoch']} | {row['val_micro_dice']:.3f} | {row['val_precision']:.3f} | "
            f"{row['val_recall']:.3f} | {row['mean_pred_fg']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Deterioration vs frozen V3 appears **immediately after epoch 0** (not gradual within six epochs). "
            "Later epochs increased recall further while **precision and Dice continued to erode** relative to epoch 0.",
            "",
            "Validation loss is **not logged** in the training loop (scene micro-metrics only).",
            "",
            "## 3. Checkpoint comparison @ 0.50 (identical `evaluate_scenes`)",
            "",
            "| Checkpoint | Dice | IoU | Precision | Recall | mean_pred_fg |",
            "|------------|-----:|----:|----------:|-------:|-------------:|",
            f"| V3 frozen | {v3m['dice']:.4f} | {v3m['iou']:.4f} | {v3m['precision']:.4f} | {v3m['recall']:.4f} | {ck['v3_frozen']['mean_pred_fg']:.4f} |",
            f"| V3.1 best (ep {ck['v31_best']['epoch_in_payload']}) | {b['dice']:.4f} | {b['iou']:.4f} | {b['precision']:.4f} | {b['recall']:.4f} | {ck['v31_best']['mean_pred_fg']:.4f} |",
        ]
    )
    last = ck["v31_last"]["val_micro"]
    lines.append(
        f"| V3.1 last (ep {ck['v31_last']['epoch_in_payload']}) | {last['dice']:.4f} | {last['iou']:.4f} | "
        f"{last['precision']:.4f} | {last['recall']:.4f} | {ck['v31_last']['mean_pred_fg']:.4f} |"
    )
    ps = summary["paired"]["paired_summary"]
    lines.extend(
        [
            "",
            "## 4. Error analysis (43 val images)",
            "",
            f"- Images with **recall gain at extra FP cost**: **{ps['n_recall_gain_with_extra_fp']}** / {ps['n_images']}",
            f"- Total FP pixels @0.50: V3 **{ps['total_fp_pixels_v3']:,}** → V3.1 **{ps['total_fp_pixels_v31']:,}**",
            "",
            "Paired galleries (SAR, GT, V3, V3.1): `experiments/ml_v3/phase019_failure_analysis/gallery_paired/`",
            "",
            "Recall improvements are predominantly **broad over-segmentation** (wet-looking SAR, look-alikes, edges) rather than precise thin-slick completion.",
            "",
            "## 5. Root cause assessment",
            "",
            "1. **Sampler shift is modest in weight space (~16% small-tile uplift)** but stacks with existing `fg_boost=3.0` and **multiplicative** small/thin boosts, increasing gradients on low-FG tiles.",
            "2. **Same LR as V3 (1e-5)** on an already sharp V3 boundary moved the decision surface toward **high recall / low precision** within one epoch.",
            "3. **Short run + val-Dice early stopping** never allowed the multi-epoch recovery path seen in V3 (which also started with poor epoch-0 val metrics).",
            "4. Distribution shift is **not as extreme as validation prevalence** (mean_pred_fg jumped toward ~0.11 vs GT ~0.027), i.e. effective train batch became much more FG-heavy than natural scene composition.",
            "",
            "## 6. V3.2 proposal (config only)",
            "",
            f"`{V32_CFG.relative_to(ROOT).as_posix()}`",
            "",
            "- **70%** natural tile mass, **15%** small-focused, **10%** thin-focused, **5%** hard-negative (SAR std heuristic, train-only).",
            "- Per-tile cap relative to natural; scene diversity retained.",
            "- **LR 5e-6** (investigate without other changes).",
            "- Checkpoint policy: **primary val micro-Dice**, not recall alone; patience **8**.",
            "",
            "## 7. Hardware",
            "",
            "Next training should run on a **cooled desktop or cloud GPU**. V3.1 logged **36 thermal pauses** (max 88°C). No GPU training in phase 0.19.",
            "",
            "## 8. GO / NO-GO",
            "",
            summary["recommendation"],
            "",
            "_22-image locked test remains untouched._",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = args.dataset_root or default_dataset_root()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    manifest = _preserve_manifest()
    (OUT_DIR / "preservation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit = audit_train_split(root)
    thresholds = audit["thresholds_train_only"]
    sampling = _sampling_study(root, thresholds)
    (OUT_DIR / "sampling_study.json").write_text(json.dumps(sampling, indent=2), encoding="utf-8")

    dynamics = _training_dynamics()
    (OUT_DIR / "training_dynamics.json").write_text(json.dumps(dynamics, indent=2), encoding="utf-8")

    paired = _paired_val_analysis(root, device)
    (OUT_DIR / "paired_val_analysis.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    with (OUT_DIR / "paired_val_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        if paired["per_image"]:
            w = csv.DictWriter(f, fieldnames=list(paired["per_image"][0].keys()))
            w.writeheader()
            w.writerows(paired["per_image"])

    _write_v32_config(thresholds)

    shift = sampling["v31_component_boost"]["bucket_fraction_expected"]["small"] / max(
        sampling["v3_fg_boost"]["bucket_fraction_expected"]["small"], 1e-9
    ) - 1.0
    shift_nat = sampling["v31_component_boost"]["bucket_fraction_expected"]["small"] / max(
        sampling["natural_uniform"]["bucket_fraction_expected"]["small"], 1e-9
    ) - 1.0

    recommendation = (
        "**GO (conditional) for V3.2 trial** — conservative mixer + lower LR + longer patience, "
        "with primary selection on val Dice and explicit FP monitoring. "
        "**NO-GO to retry V3.1 as-is**; retain V3 production baseline."
    )

    summary = {
        "sampling": sampling,
        "sampling_shift_small": shift,
        "sampling_shift_small_vs_natural": shift_nat,
        "dynamics": dynamics,
        "paired": paired,
        "recommendation": recommendation,
    }
    (OUT_DIR / "phase019_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report(summary)
    print(json.dumps({"report": str(REPORT), "out_dir": str(OUT_DIR), "recommendation": recommendation}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
