"""
ML V3.1 — Small-slick-aware training (sampler-only change from V3).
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
    build_train_tile_index,
    compare_sampler_distributions,
    compute_sampler_weights,
    compute_sampler_weights_v31,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_split
from ml.evaluation.external.cantarell_recall_analysis import metrics_at_threshold, render_diagnostic_panel
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.cantarell_strata_metrics import evaluate_with_strata
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path, load_cantarell_v3_model, sha256_file
from ml.evaluation.external.cantarell_recall_analysis import select_operating_profiles

V3_CKPT = default_checkpoint_path(ROOT)
V3_FROZEN_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0"
EXP_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v31"
OUT_ANALYSIS = EXP_DIR / "phase018_small_slick"
REPORT = ROOT / "docs" / "ML_V3_PHASE018_SMALL_SLICK_REPORT.md"

VAL_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
PRIMARY = 0.50


def _phase16():
    path = ROOT / "scripts" / "ml_v3_phase16_cantarell_finetune.py"
    spec = importlib.util.spec_from_file_location("p16", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def verify_v3_frozen() -> Dict[str, Any]:
    sh = sha256_file(V3_CKPT)
    return {
        "path": str(V3_CKPT),
        "sha256": sh,
        "verified": sh.lower() == V3_SHA.lower(),
        "immutable": True,
    }


def run_val_comparison(
    v31_ckpt: Path,
    thresholds: Dict[str, Any],
    dataset_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    val = load_split(dataset_root, "val")
    v3_model, _ = load_cantarell_v3_model(V3_CKPT, device=device)
    v31_model, _ = load_cantarell_v3_model(v31_ckpt, device=device, verify_sha=False)
    v3_ev = evaluate_scenes(v3_model, val, device, threshold=PRIMARY)
    v31_ev = evaluate_scenes(v31_model, val, device, threshold=PRIMARY)
    v3_st = evaluate_with_strata(v3_model, val, device, thresholds, threshold=PRIMARY)
    v31_st = evaluate_with_strata(v31_model, val, device, thresholds, threshold=PRIMARY)
    v3_probs, v3_gts = [], []
    for s in val:
        from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv, load_mask_binary
        from ml.evaluation.external.scene_infer import infer_scene_prob

        img, _ = load_sar_uint8_vv(s.image_path)
        v3_probs.append(infer_scene_prob(v3_model, img, device))
        v3_gts.append(load_mask_binary(s.mask_path))
    sweep_v31 = []
    v31_probs, v31_gts = [], []
    for s in val:
        from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv, load_mask_binary
        from ml.evaluation.external.scene_infer import infer_scene_prob

        img, _ = load_sar_uint8_vv(s.image_path)
        p = infer_scene_prob(v31_model, img, device)
        v31_probs.append(p)
        v31_gts.append(load_mask_binary(s.mask_path))
    sweep_v31 = [metrics_at_threshold(v31_probs, v31_gts, t) for t in VAL_THRESHOLDS]
    return {
        "v3_frozen_val_at_0_50": v3_ev,
        "v31_val_at_0_50": v31_ev,
        "v3_strata": v3_st,
        "v31_strata": v31_st,
        "v31_threshold_sweep": sweep_v31,
        "v31_profiles": select_operating_profiles(sweep_v31),
    }


def write_report(summary: Dict[str, Any]) -> None:
    vc = summary.get("validation_compare")
    lines = [
        "# ML V3.1 Phase 0.18 — Small-slick-aware training",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## V3 preservation",
        f"- Frozen V3 SHA verified: **{summary['v3_frozen']['verified']}**",
        f"- V3.1 checkpoint: `{summary.get('v31_checkpoint_sha', 'PENDING')}`",
        "",
        "## Sampler (only change)",
        f"- Small-tile weight uplift: **{summary.get('sampler_compare', {}).get('uplift_small_tiles', 1):.2f}×**",
        f"- Train components audited: **{summary.get('audit_n_components', summary.get('audit', {}).get('n_components', 'PENDING'))}**",
        "",
    ]
    if not vc:
        lines.extend(
            [
                "## Validation @ 0.50",
                "",
                "_Pending V3.1 training checkpoint — run `scripts/ml_v3_phase18_small_slick_v31.py --train`._",
                "",
            ]
        )
    else:
        v3m = vc["v3_frozen_val_at_0_50"]["micro"]
        m = vc["v31_val_at_0_50"]["micro"]
        lines.extend(
            [
                "## Validation @ 0.50",
                "",
                "| Metric | V3 | V3.1 |",
                "|--------|-----|------|",
                f"| Dice | {v3m['dice']:.4f} | {m['dice']:.4f} |",
                f"| IoU | {v3m['iou']:.4f} | {m['iou']:.4f} |",
                f"| Precision | {v3m['precision']:.4f} | {m['precision']:.4f} |",
                f"| Recall | {v3m['recall']:.4f} | {m['recall']:.4f} |",
                "",
                "## Strata recall (val, train-fitted thresholds)",
            ]
        )
        for tag in ("small_slick", "thin_slick", "large_slick"):
            s3 = vc["v3_strata"]["strata_micro"].get(tag, {})
            s31 = vc["v31_strata"]["strata_micro"].get(tag, {})
            if s3:
                lines.append(
                    f"- **{tag}**: V3 recall **{s3.get('recall', 0):.3f}** (n={s3.get('n_images')}) → "
                    f"V3.1 **{s31.get('recall', 0):.3f}** (n={s31.get('n_images')}); "
                    f"precision {s3.get('precision', 0):.3f} → {s31.get('precision', 0):.3f}"
                )
    lines.extend(
        [
            "",
            "## Decision",
            summary.get("decision", "PENDING"),
            "",
            "## Training",
            f"- Status: {summary.get('training', {}).get('status')}",
            f"- Best epoch: {summary.get('training', {}).get('best_epoch')}",
            f"- Thermal: {summary.get('training', {}).get('watcher_stats')}",
            "",
            "_Test set 22 not used in this phase._",
        ]
    )
    REPORT.write_text("\n".join(str(x) for x in lines), encoding="utf-8")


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

    v3frozen = verify_v3_frozen()
    if not v3frozen["verified"]:
        print("V3 SHA mismatch")
        return 1

    audit = audit_train_split(root)
    thresholds = audit["thresholds_train_only"]
    (OUT_ANALYSIS / "train_component_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    with (OUT_ANALYSIS / "train_components.csv").open("w", newline="", encoding="utf-8") as f:
        if audit["components"]:
            w = csv.DictWriter(f, fieldnames=list(audit["components"][0].keys()))
            w.writeheader()
            w.writerows(audit["components"])

    train_samples = load_split(root, "train")
    tile_index = build_train_tile_index(train_samples)
    sid_map = {s.sample_id: s for s in train_samples}
    w_base = compute_sampler_weights(tile_index, sid_map, fg_boost=3.0, small_slick_extra=1.0)
    w_v31, tile_meta = compute_sampler_weights_v31(tile_index, sid_map, thresholds)
    sampler_cmp = compare_sampler_distributions(w_base, w_v31, tile_meta)
    (OUT_ANALYSIS / "sampler_comparison.json").write_text(
        json.dumps({"baseline": "v0_fg_boost", "v31": sampler_cmp, "n_tiles": len(tile_index)}, indent=2),
        encoding="utf-8",
    )
    (OUT_ANALYSIS / "sampler_tile_weights_v31.csv").write_text(
        "tile_idx,sample_id,n_small,n_thin,weight\n"
        + "\n".join(
            f"{m['tile_idx']},{m['sample_id']},{m['n_small']},{m['n_thin']},{w_v31[m['tile_idx']]:.8f}"
            for m in tile_meta
        ),
        encoding="utf-8",
    )

    training_result: Dict[str, Any] = {"status": "not_run"}
    if args.train and not args.eval_only:
        p16 = _phase16()
        from ml.utils.gpu_safety import assert_training_allowed, load_policy, wait_temp_stable, GpuSafetyWatcher, THERMAL_EXIT_CODE, ThermalEmergency

        try:
            assert_training_allowed()
        except SystemExit:
            return THERMAL_EXIT_CODE
        if not torch.cuda.is_available():
            print("CUDA required for training")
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
        training_result = p16.run_training(
            root,
            device,
            resume=args.resume,
            max_epochs=20,
            max_steps=None,
            augment=True,
            watcher=watcher,
            exp_dir=EXP_DIR,
            init_ckpt=V3_CKPT,
            init_sha=V3_SHA,
            loss_mode="bce_dice",
            experiment_id="CANTARELL_SOS_SMALL_SLICK_V31",
            sampler_weights=w_v31,
            sampler_profile="v31_component_aware",
            extra_config={
                "v31_thresholds_train": thresholds,
                "sampler_small_component_boost": 2.25,
                "sampler_thin_component_boost": 1.75,
                "change_from_v3": "sampler_only",
            },
        )
    elif args.eval_only or (EXP_DIR / "checkpoints" / "checkpoint_best.pt").is_file():
        tr_path = EXP_DIR / "training_result.json"
        if tr_path.is_file():
            training_result = json.loads(tr_path.read_text(encoding="utf-8"))

    ckpt = EXP_DIR / "checkpoints" / "checkpoint_best.pt"
    if not ckpt.is_file():
        summary = {
            "v3_frozen": v3frozen,
            "audit_n_components": audit["n_components"],
            "sampler_compare": sampler_cmp,
            "training": training_result,
            "decision": "NO-GO — training not completed",
        }
        (OUT_ANALYSIS / "phase018_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_report(summary)
        print("No checkpoint — train with --train")
        return 0

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    val_cmp = run_val_comparison(ckpt, thresholds, root, device)

    # Gallery (val)
    gal = OUT_ANALYSIS / "gallery"
    v31_model, _ = load_cantarell_v3_model(ckpt, device=device, verify_sha=False)
    for s in load_split(root, "val")[:12]:
        from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv, load_mask_binary
        from ml.evaluation.external.scene_infer import infer_scene_prob

        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(v31_model, img, device)
        render_diagnostic_panel(gal / f"{s.sample_id}.png", img, gt, prob, PRIMARY, title=s.sample_id)

    v31_sha = sha256_file(ckpt)
    v3m = val_cmp["v3_frozen_val_at_0_50"]["micro"]
    m = val_cmp["v31_val_at_0_50"]["micro"]
    v3r, mrec = v3m["recall"], m["recall"]
    v3prec, mprec = v3m["precision"], m["precision"]
    v3dice, mdice = v3m["dice"], m["dice"]
    if mrec > v3r + 0.01 and mprec >= v3prec - 0.05 and mdice >= v3dice - 0.02:
        decision = "GO — freeze V3.1 as candidate (val recall up, precision and Dice acceptable)"
    elif mrec > v3r and (mprec < v3prec - 0.05 or mdice < v3dice - 0.05):
        decision = (
            "NO-GO / TRADE-OFF — micro recall rose but precision and/or Dice fell sharply; "
            "do not freeze V3.1; keep V3 baseline"
        )
    else:
        decision = "NO-GO — keep V3 baseline; sampler change did not improve val recall"

    summary = {
        "phase": "0.18",
        "v3_frozen": v3frozen,
        "audit": {"n_components": audit["n_components"], "thresholds": thresholds},
        "sampler_compare": sampler_cmp,
        "training": training_result,
        "validation_compare": val_cmp,
        "v31_checkpoint_sha": v31_sha,
        "decision": decision,
    }
    (OUT_ANALYSIS / "phase018_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_ANALYSIS / "threshold_sweep_v31.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(val_cmp["v31_threshold_sweep"][0].keys()))
        w.writeheader()
        w.writerows(val_cmp["v31_threshold_sweep"])
    write_report(summary)
    print(json.dumps({"decision": decision, "v31_val_dice": val_cmp["v31_val_at_0_50"]["micro"]["dice"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
