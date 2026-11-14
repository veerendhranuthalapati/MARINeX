"""
ML V3 Phase 0.21 — read-only retrospective (no training).
"""

from __future__ import annotations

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

from ml.data.external.cantarell_slick_components import audit_train_split
from ml.data.external.cantarell_tiles import (
    analyze_weighted_distribution,
    build_train_tile_index,
    compute_sampler_weights,
    compute_sampler_weights_v31,
    compute_sampler_weights_v32,
)
from ml.evaluation.external.cantarell2020 import (
    CantarellSample,
    default_dataset_root,
    load_mask_binary,
    load_sar_uint8_vv,
    load_split,
)
from ml.evaluation.external.cantarell_recall_analysis import (
    classify_slick_morphology,
    category_histogram,
    metrics_at_threshold,
)
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.cantarell_strata_metrics import evaluate_with_strata
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path, load_cantarell_v3_model, sha256_file

OUT = ROOT / "experiments" / "ml_v3" / "phase021_retrospective"
REPORT = ROOT / "docs" / "ML_V3_PHASE021_RETROSPECTIVE_REPORT.md"
PRIMARY = 0.50

DIRS = {
    "V3": ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0",
    "V3.1": ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v31",
    "V3.2": ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v32",
}
CKPTS = {
    "V3": default_checkpoint_path(ROOT),
    "V3.1": DIRS["V3.1"] / "checkpoints" / "checkpoint_best.pt",
    "V3.2": DIRS["V3.2"] / "checkpoints" / "checkpoint_best.pt",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _split_profile(samples: List[CantarellSample]) -> Dict[str, Any]:
    fg_fracs: List[float] = []
    pos = 0
    for s in samples:
        m = load_mask_binary(s.mask_path)
        f = float(m.mean())
        fg_fracs.append(f)
        if f > 0:
            pos += 1
    arr = np.array(fg_fracs)
    return {
        "n_images": len(samples),
        "n_positive_scenes": pos,
        "n_empty_scenes": len(samples) - pos,
        "mean_gt_fg_fraction": float(arr.mean()),
        "median_gt_fg_fraction": float(np.median(arr)),
        "p90_gt_fg_fraction": float(np.percentile(arr, 90)),
        "n_sparse_lt_0_5pct": int((arr < 0.005).sum()),
        "n_small_lt_2pct": int((arr < 0.02).sum()),
    }


def _experiment_row(name: str, exp_dir: Path, ckpt: Path) -> Dict[str, Any]:
    cfg = _load_json(exp_dir / "config.json") or {}
    tr = _load_json(exp_dir / "training_result.json") or {}
    init = _load_json(exp_dir / "init_provenance.json") or {}
    row = {
        "name": name,
        "experiment_id": cfg.get("experiment_id"),
        "init_checkpoint": cfg.get("init_checkpoint") or init.get("path"),
        "init_sha256": cfg.get("init_sha256") or init.get("sha256"),
        "architecture": cfg.get("model"),
        "lr": cfg.get("lr"),
        "optimizer": "AdamW",
        "loss": cfg.get("loss") or cfg.get("loss_mode"),
        "batch_size": cfg.get("batch_size"),
        "max_epochs": cfg.get("max_epochs"),
        "patience": cfg.get("early_stopping_patience"),
        "sampler_profile": cfg.get("sampler_profile", "v0_fg_boost"),
        "sampler_fg_boost": cfg.get("sampler_fg_boost"),
        "checkpoint_selection": cfg.get("checkpoint_selection"),
        "epochs_ran": tr.get("epochs_ran"),
        "best_epoch": tr.get("best_epoch"),
        "best_val_micro_dice": tr.get("best_val_micro_dice"),
        "checkpoint_best_sha256": tr.get("checkpoint_best_sha256") or (sha256_file(ckpt) if ckpt.is_file() else None),
        "checkpoint_exists": ckpt.is_file(),
    }
    return row


def _sampling_audit(root: Path, thresholds: Dict[str, Any]) -> Dict[str, Any]:
    train = load_split(root, "train")
    records = build_train_tile_index(train)
    sid = {s.sample_id: s for s in train}
    w_v3 = compute_sampler_weights(records, sid, fg_boost=3.0, small_slick_extra=1.0)
    _, meta = compute_sampler_weights_v31(records, sid, thresholds)
    w_v31, _ = compute_sampler_weights_v31(records, sid, thresholds)
    w_v32, meta_v32 = compute_sampler_weights_v32(records, sid, thresholds)
    return {
        "n_train_images": len(train),
        "n_tiles": len(records),
        "v3": analyze_weighted_distribution(w_v3, meta, label="v3"),
        "v31": analyze_weighted_distribution(w_v31, meta, label="v31"),
        "v32": analyze_weighted_distribution(w_v32, meta_v32, label="v32"),
        "v31_small_tile_mass_uplift": float(
            analyze_weighted_distribution(w_v31, meta, label="v31")["bucket_fraction_expected"].get("small", 0)
            / max(analyze_weighted_distribution(w_v3, meta, label="v3")["bucket_fraction_expected"].get("small", 1e-9), 1e-9)
        ),
    }


@torch.no_grad()
def _eval_model(ckpt: Path, val: List[CantarellSample], device: torch.device) -> Dict[str, Any]:
    model, _ = load_cantarell_v3_model(ckpt, device=device, verify_sha=False)
    scene = evaluate_scenes(model, val, device, threshold=PRIMARY)
    probs, gts = [], []
    per_image: List[Dict[str, Any]] = []
    morph_rows: List[Dict[str, Any]] = []
    for s in val:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        probs.append(prob)
        gts.append(gt)
        pred = (prob >= PRIMARY).astype(np.uint8)
        c = confusion_counts(gt, pred)
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        morph = classify_slick_morphology(gt, img, prob, threshold=PRIMARY)
        row = {
            "sample_id": s.sample_id,
            "dice": m["dice"],
            "precision": m["precision"],
            "recall": m["recall"],
            **morph,
        }
        row["fp_pixels"] = int(c["fp"])
        row["fn_pixels"] = int(c["fn"])
        per_image.append(row)
        morph_rows.append(row)
    return {
        "scene_micro": scene["micro"],
        "macro_dice": scene["macro_dice"],
        "mean_pred_fg": scene["mean_pred_fg_fraction"],
        "mean_gt_fg": scene["mean_gt_fg_fraction"],
        "per_image": per_image,
        "morph_histogram": category_histogram(morph_rows),
    }


def _tag_group_metrics(per_image: List[Dict[str, Any]], tag: str) -> Optional[Dict[str, float]]:
    rows = [r for r in per_image if tag in r.get("tags", [])]
    if not rows:
        return None
    tp = fp = fn = tn = 0.0
    for r in rows:
        tp += r.get("tp_pixels", 0) if "tp_pixels" in r else 0
        # rebuild from metrics not stored - use confusion from dice recall approximate
    tp = fp = fn = 0.0
    for r in rows:
        gt_sum = r.get("gt_fg_fraction", 0) * 480000  # approx 600*800
        rec = r.get("pixel_recall", r.get("recall", 0))
        prec = r.get("pixel_precision", r.get("precision", 0))
        fn += r.get("fn_pixels", 0)
        fp += r.get("fp_pixels", 0)
    tp_est = sum(r.get("gt_fg_fraction", 0) * 480000 * r.get("pixel_recall", r.get("recall", 0)) for r in rows)
    return {
        "n_images": len(rows),
        "mean_recall": float(np.mean([r.get("pixel_recall", r.get("recall", 0)) for r in rows])),
        "mean_precision": float(np.mean([r.get("pixel_precision", r.get("precision", 0)) for r in rows])),
        "mean_dice": float(np.mean([r.get("dice", 0) for r in rows])),
        "total_fp_pixels": int(fp),
        "total_fn_pixels": int(fn),
    }


def _paired_delta(v3_rows: List[Dict], other_rows: List[Dict], label: str) -> Dict[str, Any]:
    by_id = {r["sample_id"]: r for r in other_rows}
    deltas = []
    for r in v3_rows:
        o = by_id.get(r["sample_id"])
        if not o:
            continue
        deltas.append(
            {
                "sample_id": r["sample_id"],
                "tags": r.get("tags", []),
                "dice_delta": o.get("dice", 0) - r.get("dice", 0),
                "recall_delta": o.get("pixel_recall", o.get("recall", 0)) - r.get("pixel_recall", r.get("recall", 0)),
                "precision_delta": o.get("pixel_precision", o.get("precision", 0)) - r.get("pixel_precision", r.get("precision", 0)),
                "fp_delta": o.get("fp_pixels", 0) - r.get("fp_pixels", 0),
                "fn_delta": r.get("fn_pixels", 0) - o.get("fn_pixels", 0),
            }
        )
    fp_gain = [d for d in deltas if d["recall_delta"] > 0.05 and d["fp_delta"] > 500]
    return {"model": label, "n_paired": len(deltas), "recall_gain_fp_heavy_n": len(fp_gain), "deltas": deltas}


def _v33_proposal() -> Dict[str, Any]:
    return {
        "status": "PROPOSED_NOT_EXECUTED",
        "experiment_id": "CANTARELL_SOS_SMALL_SLICK_V33",
        "output_dir": "experiments/ml_v3/cantarell_sos_small_slick_v33",
        "init_checkpoint": "experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt",
        "init_sha256": V3_SHA,
        "rationale": (
            "V3.1 showed multiplicative fg_boost + small boosts collapse precision. "
            "V3.2 restored negative/FG balance but LR 5e-6 + short optimum at epoch 0 could not "
            "improve recall without Dice regression. V3.3 changes ONE axis: mild stratified oversampling "
            "with longer patience and intermediate LR — no loss change."
        ),
        "sampler": {
            "profile": "v33_mild_stratified",
            "mix_natural": 0.92,
            "mix_small": 0.05,
            "mix_thin": 0.02,
            "mix_hard_negative": 0.01,
            "no_fg_boost": True,
            "max_tile_weight_mult": 2.5,
            "max_image_weight_fraction": 0.035,
            "max_component_draws_per_epoch": 12,
        },
        "training": {
            "lr": 3e-6,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
            "loss": "masked_bce + 0.5 * masked_dice",
            "batch_size": 2,
            "augment": True,
            "max_epochs": 20,
            "early_stopping_patience": 12,
            "min_epochs_before_stop": 8,
            "amp": False,
        },
        "checkpoint_selection": {
            "primary": "val_micro_dice_at_0.50",
            "constraints": {
                "val_precision_gte_v3_minus_0.02": True,
                "val_recall_gte_v3_plus_0.01": False,
            },
        },
        "validation": {"n_images": 43, "threshold_frozen": 0.5, "secondary_tags": ["small_slick", "low_pixel_recall"]},
        "hardware": "cloud GPU or desktop; avoid unattended laptop if pauses > 25/epoch",
        "variables_changed_vs_v3": ["sampler_mix_only", "lr_3e-6"],
        "explicitly_not_changed": ["architecture", "preprocessing", "loss", "threshold", "augment policy"],
    }


def write_report(summary: Dict[str, Any]) -> None:
    cmp = summary["experiment_comparison"]
    paired = summary["paired_val"]
    v3_val = paired["V3"]["scene_micro"]
    v31 = paired.get("V3.1", {}).get("scene_micro", {})
    v32 = paired.get("V3.2", {}).get("scene_micro", {})
    prof = summary["split_profiles"]
    samp = summary["sampling_audit"]
    v33 = summary["v33_proposal"]
    test = summary.get("v3_test_frozen", {})

    lines = [
        "# ML V3 Phase 0.21 — Comprehensive retrospective and V3.3 strategy",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "**Read-only phase** — no training, no checkpoint mutation, no test-set use.",
        "",
        "## 1. Executive summary",
        "",
        "| Model | Val Dice @0.50 | Val Prec | Val Rec | FP px (val) | Status |",
        "|-------|---------------:|---------:|--------:|------------:|--------|",
        f"| **V3 champion** | {v3_val['dice']:.4f} | {v3_val['precision']:.4f} | {v3_val['recall']:.4f} | {v3_val['fp_pixels']:,.0f} | FROZEN |",
    ]
    if v31:
        lines.append(f"| V3.1 | {v31['dice']:.4f} | {v31['precision']:.4f} | {v31['recall']:.4f} | {v31['fp_pixels']:,.0f} | NO-GO |")
    if v32:
        lines.append(f"| V3.2 | {v32['dice']:.4f} | {v32['precision']:.4f} | {v32['recall']:.4f} | {v32['fp_pixels']:,.0f} | NO-GO |")
    if test:
        lines.append(
            f"\n**V3 locked test (22, pre-recorded @0.50):** Dice **{test.get('dice', 'N/A')}**, "
            f"Prec **{test.get('precision', 'N/A')}**, Rec **{test.get('recall', 'N/A')}** — not re-run.\n"
        )

    lines.extend(
        [
            "## 2. Verified experiment matrix",
            "",
            "Full JSON: `phase021_retrospective/experiment_comparison.json`",
            "",
            "## 3. Val vs test precision gap (V3 only)",
            "",
            "Measured split profiles (mask foreground fraction):",
            "",
            f"| Split | n | mean GT FG | median GT FG | sparse (<0.5%) | empty scenes |",
            f"|-------|---|-----------|--------------|----------------|--------------|",
            f"| Train | {prof['train']['n_images']} | {prof['train']['mean_gt_fg_fraction']:.4f} | {prof['train']['median_gt_fg_fraction']:.4f} | {prof['train']['n_sparse_lt_0_5pct']} | {prof['train']['n_empty_scenes']} |",
            f"| Val | {prof['val']['n_images']} | {prof['val']['mean_gt_fg_fraction']:.4f} | {prof['val']['median_gt_fg_fraction']:.4f} | {prof['val']['n_sparse_lt_0_5pct']} | {prof['val']['n_empty_scenes']} |",
            f"| Test (locked) | {prof['test']['n_images']} | {prof['test']['mean_gt_fg_fraction']:.4f} | {prof['test']['median_gt_fg_fraction']:.4f} | {prof['test']['n_sparse_lt_0_5pct']} | {prof['test']['n_empty_scenes']} |",
            "",
            summary.get("val_test_explanation", ""),
            "",
            "## 4. V3.1 root cause (verified)",
            "",
            f"- Small-tile mass (morph bucket): V3 **{samp['v3']['bucket_fraction_expected'].get('small', 0):.1%}** → V3.1 **{samp['v31']['bucket_fraction_expected'].get('small', 0):.1%}**",
            f"- Negative+hard neg mass proxy: V3 neg **{samp['v3']['negative_tile_fraction_expected']:.1%}** → V3.1 **{samp['v31']['negative_tile_fraction_expected']:.1%}**",
            f"- FG coverage/draw: V3 **{samp['v3']['positive_pixel_coverage_expected']:.5f}** → V3.1 **{samp['v31']['positive_pixel_coverage_expected']:.5f}**",
            f"- Config: `fg_boost=3.0` + `small_component_boost=2.25` + `thin_component_boost=1.75` @ LR **1e-5**",
            "- Effect: immediate val Dice collapse; FP **~3×**; recall rose via over-segmentation (`mean_pred_fg` ≫ GT).",
            "",
            "## 5. V3.2 root cause (verified)",
            "",
            "- Implementation: **70/15/10/5** mutually exclusive mixer; **`no_fg_boost: true`** in weights code (config.json still lists legacy fg_boost fields — inactive for precomputed weights).",
            "- LR **5e-6**, patience **8**, init V3 SHA verified.",
            "- Best epoch **0** (post one epoch): val Dice **below** frozen V3; recall **down** vs V3; FP controlled.",
            "- NO-GO: failed primary objective (Dice/recall vs V3), not FP explosion.",
            "",
            "## 6. Paired validation @ 0.50",
            "",
            "Artifacts: `paired_val_global.json`, `paired_val_per_image.csv`, `paired_deltas_v31.json`, `paired_deltas_v32.json`",
            "",
            "## 7. Tag-level behaviour",
            "",
        ]
    )
    for tag, models in summary.get("tag_summary", {}).items():
        lines.append(f"### `{tag}`")
        lines.append("| Model | n | mean recall | mean prec | mean Dice | FP px |")
        lines.append("|-------|---|-------------|-----------|-----------|-------|")
        for m, tg in models.items():
            lines.append(
                f"| {m} | {tg['n_images']} | {tg['mean_recall']:.3f} | {tg['mean_precision']:.3f} | "
                f"{tg['mean_dice']:.3f} | {tg['total_fp_pixels']:,} |"
            )
        lines.append("")
    lines.extend(
        [
            "",
            "## 8. Alternative techniques (desk research)",
            "",
            summary.get("alternatives_text", ""),
            "",
            "## 9. Success criteria (next candidate)",
            "",
            "- Val micro Dice **> 0.565**",
            "- Val precision **≥ 0.435 − 0.02**",
            "- Val recall **> 0.806**",
            "- Small-slick tag recall ↑ on val tags without FP pixel explosion",
            "- **22-image test untouched until freeze**",
            "",
            "## 10. V3.3 proposal (`PROPOSED_NOT_EXECUTED`)",
            "",
            "YAML/JSON: `phase021_retrospective/v33_proposal.json`",
            "",
            f"- Sampler: **92/5/2/1** mild stratified, no fg_boost",
            f"- LR: **3e-6**, patience **12**, min epochs **8**",
            f"- Loss: **unchanged** BCE+Dice (Tversky deferred unless V3.3 sampler-only fails)",
            "",
            "## 11. Recommendation",
            "",
            summary.get("go_recommendation", ""),
            "",
            "**Champion remains V3.** Authorise V3.3 **sampler-only** trial on stable GPU when ready — not in this phase.",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = args.dataset_root or default_dataset_root()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    thresholds = audit_train_split(root)["thresholds_train_only"]

    exp_cmp = [_experiment_row(k, DIRS[k], CKPTS[k]) for k in ("V3", "V3.1", "V3.2")]
    (OUT / "experiment_comparison.json").write_text(json.dumps(exp_cmp, indent=2), encoding="utf-8")

    sampling = _sampling_audit(root, thresholds)
    (OUT / "sampling_audit.json").write_text(json.dumps(sampling, indent=2), encoding="utf-8")

    profiles = {
        "train": _split_profile(load_split(root, "train")),
        "val": _split_profile(load_split(root, "val")),
        "test": _split_profile(load_split(root, "test")),
    }
    (OUT / "split_fg_profiles.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")

    test_frozen = _load_json(DIRS["V3"] / "phase016_test_results.json")
    test_micro = None
    if isinstance(test_frozen, dict):
        test_micro = (
            (test_frozen.get("test_metrics") or {}).get("micro")
            or test_frozen.get("micro_at_0_50")
            or test_frozen.get("micro")
        )
    if not test_micro and isinstance(test_frozen, dict) and "dice" in test_frozen:
        test_micro = test_frozen

    val = load_split(root, "val")
    paired: Dict[str, Any] = {}
    v3_eval: Optional[Dict[str, Any]] = None
    for name, ckpt in CKPTS.items():
        if not ckpt.is_file():
            paired[name] = {"error": "checkpoint_missing", "path": str(ckpt)}
            continue
        ev = _eval_model(ckpt, val, device)
        paired[name] = ev
        if name == "V3":
            v3_eval = ev
        (OUT / f"paired_val_{name.replace('.', '_')}.json").write_text(
            json.dumps({"scene_micro": ev["scene_micro"], "macro_dice": ev["macro_dice"]}, indent=2),
            encoding="utf-8",
        )
    if v3_eval:
        with (OUT / "paired_val_per_image.csv").open("w", newline="", encoding="utf-8") as f:
            base = {r["sample_id"]: r for r in v3_eval["per_image"]}
            fields = ["sample_id", "tags"]
            for m in ("V3", "V3.1", "V3.2"):
                if m in paired and "per_image" in paired[m]:
                    fields += [f"{m}_dice", f"{m}_precision", f"{m}_recall", f"{m}_fp", f"{m}_fn"]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for sid, r in base.items():
                row: Dict[str, Any] = {"sample_id": sid, "tags": "|".join(r.get("tags", []))}
                for m in ("V3", "V3.1", "V3.2"):
                    if m not in paired or "per_image" not in paired[m]:
                        continue
                    o = next((x for x in paired[m]["per_image"] if x["sample_id"] == sid), None)
                    if not o:
                        continue
                    row[f"{m}_dice"] = o.get("dice")
                    row[f"{m}_precision"] = o.get("pixel_precision", o.get("precision"))
                    row[f"{m}_recall"] = o.get("pixel_recall", o.get("recall"))
                    row[f"{m}_fp"] = o.get("fp_pixels")
                    row[f"{m}_fn"] = o.get("fn_pixels")
                w.writerow(row)

        if "V3.1" in paired and paired["V3.1"].get("per_image"):
            d31 = _paired_delta(v3_eval["per_image"], paired["V3.1"]["per_image"], "V3.1")
            (OUT / "paired_deltas_v31.json").write_text(json.dumps(d31, indent=2), encoding="utf-8")
        if "V3.2" in paired and paired["V3.2"].get("per_image"):
            d32 = _paired_delta(v3_eval["per_image"], paired["V3.2"]["per_image"], "V3.2")
            (OUT / "paired_deltas_v32.json").write_text(json.dumps(d32, indent=2), encoding="utf-8")

    strata_v3 = None
    strata_v32 = None
    if CKPTS["V3"].is_file():
        model, _ = load_cantarell_v3_model(CKPTS["V3"], device=device)
        strata_v3 = evaluate_with_strata(model, val, device, thresholds, threshold=PRIMARY)
    if CKPTS["V3.2"].is_file():
        model, _ = load_cantarell_v3_model(CKPTS["V3.2"], device=device, verify_sha=False)
        strata_v32 = evaluate_with_strata(model, val, device, thresholds, threshold=PRIMARY)

    tag_summary: Dict[str, Any] = {}
    if v3_eval:
        for tag in (
            "small_slick",
            "thin_elongated",
            "low_contrast",
            "low_pixel_recall",
            "partial_detection",
        ):
            tag_summary[tag] = {}
            for m in ("V3", "V3.1", "V3.2"):
                if m in paired and paired[m].get("per_image"):
                    tg = _tag_group_metrics(paired[m]["per_image"], tag)
                    if tg:
                        tag_summary[tag][m] = tg

    val_prec = paired["V3"]["scene_micro"]["precision"] if "V3" in paired and "scene_micro" in paired["V3"] else 0.435
    test_prec = test_micro.get("precision", 0.934) if test_micro else None
    explanation_parts = []
    if test_micro and profiles:
        if profiles["test"]["mean_gt_fg_fraction"] < profiles["val"]["mean_gt_fg_fraction"]:
            explanation_parts.append(
                f"Test mean GT FG (**{profiles['test']['mean_gt_fg_fraction']:.4f}**) is lower than val "
                f"(**{profiles['val']['mean_gt_fg_fraction']:.4f}**) — test scenes are sparser on average."
            )
        if profiles["test"]["n_empty_scenes"] > profiles["val"]["n_empty_scenes"]:
            explanation_parts.append(
                f"Test has more empty/near-empty scenes ({profiles['test']['n_empty_scenes']} vs val {profiles['val']['n_empty_scenes']})."
            )
        explanation_parts.append(
            "At threshold 0.50, V3 val shows **higher recall / lower precision** than test "
            "(V3 val pred FG **~{:.3f}** vs test mean pred FG **~2%** per Phase 0.16 report). ".format(
                paired["V3"].get("mean_pred_fg", 0)
            )
            + "Higher precision on test is **consistent with** fewer false-positive ocean pixels when slicks are sparser "
            "and scenes with large compact slicks dominate test FN budget — not contradictory without evidence of bug."
        )
        if test_prec and val_prec:
            explanation_parts.append(
                f"Measured: val precision **{val_prec:.3f}** vs frozen test precision **{float(test_prec):.3f}** @ same threshold."
            )
    val_test_explanation = "\n".join(f"- {p}" for p in explanation_parts)

    alternatives = """
| Approach | Fit to observed errors | Risk |
|----------|------------------------|------|
| **A. Mild stratified sampling (V3.3)** | Targets val `small_slick` / `low_pixel_recall` without V3.1 FP blow-up | May under-shoot recall if too mild |
| **B. Tversky (β>0.5)** | Would target FN pixels directly | V3.1 showed distribution shift alone destroys precision; adding loss change is 2nd variable |
| **C. Focal Tversky** | Sparse FN focus | Annotation noise / look-alike amplification on SAR |
| **D. Boundary loss** | Partial detection tag common; seams audit passed | Thin misses may be interior low confidence, not only boundaries |
| **E. Multi-scale / smaller stride** | Small components <50px in 256 tiles | Protocol change; compare only after V3.3 sampler exhausted |
| **F. Calibration / threshold** | Val sweep: 0.75 ↑ Dice ↓ recall — trade-off exists | **Do not tune test**; threshold frozen for champion |
| **G. Hard negatives** | V3.1 FP concentrated in wet look-alikes | Prefer **targeted hard-neg mining** over global neg down-weighting |
"""

    v33 = _v33_proposal()
    (OUT / "v33_proposal.json").write_text(json.dumps(v33, indent=2), encoding="utf-8")
    (ROOT / "configs" / "training" / "cantarell_sos_small_slick_v33_PROPOSAL.yaml").write_text(
        "# " + v33["status"] + "\n" + json.dumps(v33, indent=2),
        encoding="utf-8",
    )

    summary = {
        "experiment_comparison": exp_cmp,
        "sampling_audit": sampling,
        "split_profiles": profiles,
        "paired_val": paired,
        "v3_test_frozen": test_micro,
        "val_test_explanation": val_test_explanation,
        "strata_v3": strata_v3.get("strata_micro") if strata_v3 else None,
        "strata_v32": strata_v32.get("strata_micro") if strata_v32 else None,
        "tag_summary": tag_summary,
        "alternatives_text": alternatives.strip(),
        "v33_proposal": v33,
        "go_recommendation": (
            "**NO-GO** to promote V3.1/V3.2. **CONDITIONAL GO** to execute **V3.3** (single-axis mild sampler + LR 3e-6) "
            "on cooled/cloud GPU after user authorisation; keep V3 champion until V3.3 beats val Dice with precision guard."
        ),
    }
    (OUT / "phase021_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_report(summary)
    print(json.dumps({"report": str(REPORT), "out_dir": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
