"""
ML V3 Phase 0.22 — V3.3 experiment readiness (no training).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.external.cantarell_slick_components import audit_train_split
from ml.data.external.cantarell_tiles import (
    V32_MIX_KEYS,
    analyze_weighted_distribution,
    build_train_tile_index,
    compute_sampler_weights,
    compute_sampler_weights_v31,
    compute_sampler_weights_v32,
    compute_sampler_weights_v33,
    verify_cantarell_dataset,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_split
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path, sha256_file

OUT = ROOT / "experiments" / "ml_v3" / "phase022_readiness"
REPORT = ROOT / "docs" / "ML_V3_PHASE022_READINESS_REPORT.md"

BASELINE_PATH = ROOT / "experiments" / "ml_v3" / "phase021_retrospective" / "paired_val_V3.json"

HISTORIES = {
    "V3": ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0" / "epoch_history.json",
    "V3.1": ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v31" / "epoch_history.json",
    "V3.2": ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v32" / "epoch_history.json",
}


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _lr_rationale() -> Dict[str, Any]:
    analysis: Dict[str, Any] = {"per_run": {}, "notes": []}
    for name, path in HISTORIES.items():
        hist = _load_json(path) or []
        if not hist:
            analysis["per_run"][name] = {"error": "missing_history"}
            continue
        tl = [h["train_loss"] for h in hist if "train_loss" in h]
        vd = [h["val_micro_dice"] for h in hist if "val_micro_dice" in h]
        vp = [h.get("val_precision") for h in hist]
        vr = [h.get("val_recall") for h in hist]
        mp = [h.get("mean_pred_fg") for h in hist]
        row = {
            "epochs": len(hist),
            "lr": hist[0].get("lr"),
            "train_loss_start": float(tl[0]) if tl else None,
            "train_loss_end": float(tl[-1]) if tl else None,
            "train_loss_delta": float(tl[-1] - tl[0]) if len(tl) > 1 else None,
            "val_dice_start": float(vd[0]) if vd else None,
            "val_dice_end": float(vd[-1]) if vd else None,
            "val_dice_max": float(max(vd)) if vd else None,
            "val_dice_max_epoch": int(np.argmax(vd)) if vd else None,
            "val_precision_at_best_dice": None,
            "val_recall_at_best_dice": None,
            "mean_pred_fg_at_best_dice": None,
        }
        if vd:
            bi = int(np.argmax(vd))
            row["val_precision_at_best_dice"] = vp[bi] if vp else None
            row["val_recall_at_best_dice"] = vr[bi] if vr else None
            row["mean_pred_fg_at_best_dice"] = mp[bi] if mp else None
        analysis["per_run"][name] = row

    v3 = analysis["per_run"].get("V3", {})
    v32 = analysis["per_run"].get("V3.2", {})
    analysis["v32_underfit_assessment"] = {
        "train_loss_still_decreasing": bool(
            v32.get("train_loss_delta") is not None and v32["train_loss_delta"] < 0
        ),
        "val_dice_improved_after_epoch0": bool(
            v32.get("val_dice_max_epoch") is not None and v32["val_dice_max_epoch"] == 0
        ),
        "validation_loss_logged": False,
        "lr_schedule_present": False,
        "interpretation": (
            "V3.2 train loss fell over 9 epochs but val micro-Dice never exceeded epoch-0. "
            "This is not classic long-horizon underfitting from a tiny LR; it is immediate "
            "regression from the V3 manifold followed by failed recovery. Patience 8 stopped "
            "before any epoch beat 0.542 — stopping was correct for the chosen metric, not 'too soon' "
            "for recovery that never appeared."
        ),
    }
    analysis["lr_recommendation"] = {
        "v3_reference_lr": 1e-5,
        "v32_lr": 5e-6,
        "v33_proposed_lr": 3e-6,
        "evidence_for_3e6": [
            "V3.2 at 5e-6 still moved val Dice 0.565→0.542 in one epoch — step size may be too large for sampler-shifted batches.",
            "V3 fine-tune needed ~15 epochs at 1e-5 to climb from poor epoch-1 val; V3.2 best-at-epoch-0 suggests destructive first steps, not insufficient total steps alone.",
        ],
        "evidence_against_3e6_as_fix": [
            "No run at 3e-6 exists; lowering LR does not address V3.1-style sampling if boosts reintroduced.",
            "If first-epoch regression is dominated by sampler statistics, LR change only dampens damage magnitude — V3.3 mitigates via 92/5/2/1 not only LR.",
        ],
        "recommendation": (
            "Adopt **3e-6** for V3.3 as a **conservative step from V3.2 (5e-6)** while pairing with **milder 92/5/2/1** mix. "
            "Retain **5e-6 as fallback** if V3.3 shows epoch-0 Dice within 0.01 of V3 but no recall gain after 12 epochs. "
            "Do not exceed 1e-5 without new evidence."
        ),
    }
    analysis["v3_convergence_context"] = {
        "val_dice_epoch1": v3.get("val_dice_start"),
        "val_dice_peak": v3.get("val_dice_max"),
        "epochs_to_peak": v3.get("val_dice_max_epoch"),
    }
    return analysis


def _v33_dry_run(root: Path, thresholds: Dict[str, Any]) -> Dict[str, Any]:
    train = load_split(root, "train")
    records = build_train_tile_index(train)
    sid = {s.sample_id: s for s in train}
    w_v3 = compute_sampler_weights(records, sid, fg_boost=3.0, small_slick_extra=1.0)
    _, meta = compute_sampler_weights_v31(records, sid, thresholds)
    w_v31, _ = compute_sampler_weights_v31(records, sid, thresholds)
    w_v32, meta_v32 = compute_sampler_weights_v32(records, sid, thresholds)
    w_v33, meta_v33 = compute_sampler_weights_v33(records, sid, thresholds)

    cats = {m["sampling_category"] for m in meta_v33}
    exclusive_ok = len(cats) <= 4 and cats <= set(V32_MIX_KEYS)
    mass = {c: 0.0 for c in V32_MIX_KEYS}
    for m, w in zip(meta_v33, w_v33):
        mass[m["sampling_category"]] += float(w)

    sim = analyze_weighted_distribution(w_v33, meta_v33, label="v33_dry_run", seed=42)
    return {
        "target_mix": {"natural": 0.92, "small": 0.05, "thin": 0.02, "hard_negative": 0.01},
        "mutually_exclusive_categories": exclusive_ok,
        "category_tile_counts": {c: sum(1 for m in meta_v33 if m["sampling_category"] == c) for c in V32_MIX_KEYS},
        "expected_mass": mass,
        "simulated_epoch": sim["bucket_fraction_simulated"],
        "expected_mass_normalized": sim["bucket_fraction_expected"],
        "fg_coverage_expected": sim["positive_pixel_coverage_expected"],
        "fg_coverage_simulated": sim["positive_pixel_coverage_simulated"],
        "negative_mass_proxy": sim["negative_tile_fraction_expected"],
        "max_tile_repeats_sim": sim["per_tile_repeats_max"],
        "max_image_draws_sim": sim["per_image_draws_max"],
        "no_fg_boost": True,
        "comparison": {
            "v3_small_mass": analyze_weighted_distribution(w_v3, meta, label="v3")["bucket_fraction_expected"].get("small", 0),
            "v31_small_mass": analyze_weighted_distribution(w_v31, meta, label="v31")["bucket_fraction_expected"].get("small", 0),
            "v32_small_mass": analyze_weighted_distribution(w_v32, meta_v32, label="v32")["bucket_fraction_expected"].get("small", 0),
            "v33_small_mass": mass.get("small", 0),
            "v3_fg_cov": analyze_weighted_distribution(w_v3, meta, label="v3")["positive_pixel_coverage_expected"],
            "v33_fg_cov": sim["positive_pixel_coverage_expected"],
        },
    }


def _acceptance_criteria() -> Dict[str, Any]:
    base = _load_json(BASELINE_PATH)
    if not base:
        raise FileNotFoundError(BASELINE_PATH)
    m = base["scene_micro"]
    return {
        "source": str(BASELINE_PATH.relative_to(ROOT)),
        "threshold": 0.5,
        "n_val_images": 43,
        "champion_exact": {
            "dice": m["dice"],
            "precision": m["precision"],
            "recall": m["recall"],
            "iou": m["iou"],
            "fp_pixels": int(m["fp_pixels"]),
            "fn_pixels": int(m["fn_pixels"]),
            "macro_dice": base.get("macro_dice"),
            "pr_auc": m.get("pr_auc"),
            "mean_pred_fg_note": "see paired_val_per_image.csv for scene means",
        },
        "v33_acceptance_rules_all_required": [
            "val_precision >= champion_exact.precision (no relaxation)",
            "val_dice > champion_exact.dice",
            "val_recall > champion_exact.recall",
            "val_fp_pixels <= champion_exact.fp_pixels OR justified trade with dice/rec gain",
            "small_slick_tag_mean_recall improves vs champion (secondary gate on 43-val tags)",
            "thin_elongated_tag_mean_recall improves if n>=5 scenes tagged",
        ],
        "failure_action": "Retain V3 champion; do not weaken precision guard post-hoc.",
    }


def _checkpoint_split_verify(root: Path) -> Dict[str, Any]:
    ckpt = default_checkpoint_path(ROOT)
    ds = verify_cantarell_dataset(root)
    test_freeze = _load_json(ROOT / "experiments/ml_v3/cantarell_sos_finetune_v0/test_freeze.json")
    return {
        "v3_checkpoint": {
            "path": str(ckpt.relative_to(ROOT)),
            "exists": ckpt.is_file(),
            "sha256": sha256_file(ckpt) if ckpt.is_file() else None,
            "matches_manifest": sha256_file(ckpt).lower() == V3_SHA.lower() if ckpt.is_file() else False,
        },
        "v31_checkpoint_preserved": (ROOT / "experiments/ml_v3/cantarell_sos_small_slick_v31/checkpoints/checkpoint_best.pt").is_file(),
        "v32_checkpoint_preserved": (ROOT / "experiments/ml_v3/cantarell_sos_small_slick_v32/checkpoints/checkpoint_best.pt").is_file(),
        "dataset_audit": ds,
        "splits": {
            "train": len(load_split(root, "train")),
            "val": len(load_split(root, "val")),
            "test": len(load_split(root, "test")),
        },
        "test_freeze": test_freeze,
        "test_retune_forbidden": True,
    }


def _hardware() -> Dict[str, Any]:
    stats = {}
    for name, sub in (
        ("V3", "cantarell_sos_finetune_v0"),
        ("V3.2", "cantarell_sos_small_slick_v32"),
    ):
        tr = _load_json(ROOT / "experiments/ml_v3" / sub / "training_result.json")
        if tr and tr.get("watcher_stats"):
            stats[name] = tr["watcher_stats"]
    te = ROOT / "experiments/ml_v3/cantarell_sos_finetune_v0/thermal_events.jsonl"
    n_events = 0
    max_c = None
    if te.is_file():
        for line in te.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_events += 1
            try:
                ev = json.loads(line)
                t = ev.get("temp_c") or ev.get("gpu_temp_c")
                if t is not None:
                    max_c = max(max_c or t, float(t))
            except json.JSONDecodeError:
                pass
    return {
        "prior_runs": stats,
        "v3_thermal_events_line_count": n_events,
        "v3_thermal_max_from_log_c": max_c,
        "recommendation": (
            "Use cloud GPU (A10/L4/T4) or cooled desktop. "
            "Do **not** run unattended V3.3 on RTX 3060 laptop until a **30+ min sustained load** stays below **86°C** "
            "with fewer than **10 pauses** — V3 logged **319** pause lines / max **87–88°C**; V3.2 had **44** pauses @ 88°C."
        ),
        "idle_temp_note": "Measure at job start; abort if launch wait fails.",
    }


def write_report(summary: Dict[str, Any]) -> None:
    lr = summary["lr_rationale"]
    samp = summary["v33_dry_run"]
    acc = summary["acceptance_criteria"]["champion_exact"]
    hw = summary["hardware"]
    lines = [
        "# ML V3 Phase 0.22 — V3.3 experiment readiness",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "Audit-only — **no training authorised**.",
        "",
        "## GO/NO-GO",
        "",
        summary["decision"],
        "",
        "## Task 1 — Learning-rate rationale",
        "",
        "### Epoch history signals",
        "",
        "| Run | LR | Epochs | Train loss Δ | Val Dice start | Val Dice max | Best epoch |",
        "|-----|-----|--------|--------------|----------------|--------------|------------|",
    ]
    for name in ("V3", "V3.1", "V3.2"):
        r = lr["per_run"].get(name, {})
        td = r.get("train_loss_delta")
        lines.append(
            f"| {name} | {r.get('lr')} | {r.get('epochs')} | "
            f"{'n/a' if td is None else f'{td:.4f}'} | "
            f"{r.get('val_dice_start', 0):.3f} | {r.get('val_dice_max', 0):.3f} | {r.get('val_dice_max_epoch')} |"
        )
    lines.extend(
        [
            "",
            f"**Validation loss:** not logged in training loop (scene micro-metrics only).",
            f"**LR schedule:** none (constant AdamW).",
            "",
            lr["v32_underfit_assessment"]["interpretation"],
            "",
            "### 3e-6 vs 5e-6",
            "",
            lr["lr_recommendation"]["recommendation"],
            "",
            "**For:**",
        ]
    )
    lines.extend(f"- {x}" for x in lr["lr_recommendation"]["evidence_for_3e6"])
    lines.append("\n**Against / caveats:**")
    lines.extend(f"- {x}" for x in lr["lr_recommendation"]["evidence_against_3e6_as_fix"])
    lines.extend(
        [
            "",
            "## Task 2 — V3.3 sampler dry-run (deterministic, seed 42)",
            "",
            f"- Mutually exclusive: **{samp['mutually_exclusive_categories']}**",
            f"- Expected mass: natural **{samp['expected_mass']['natural']:.3f}**, small **{samp['expected_mass']['small']:.3f}**, "
            f"thin **{samp['expected_mass']['thin']:.3f}**, hard_neg **{samp['expected_mass']['hard_negative']:.3f}**",
            f"- Simulated 1296 draws: {json.dumps({k: round(v, 4) for k, v in samp['simulated_epoch'].items()})}",
            f"- FG coverage (expected / sim): **{samp['fg_coverage_expected']:.5f}** / **{samp['fg_coverage_simulated']:.5f}**",
            f"- Negative mass proxy: **{samp['negative_mass_proxy']:.3f}** (V3 ref **{samp['comparison']['v3_fg_cov']:.5f}** FG cov — compare small mass **{samp['comparison']['v33_small_mass']:.3f}** vs V3 **{samp['comparison']['v3_small_mass']:.3f}**, V3.1 **{samp['comparison']['v31_small_mass']:.3f}**, V3.2 **{samp['comparison']['v32_small_mass']:.3f}**)",
            f"- Max tile repeats (sim): **{samp['max_tile_repeats_sim']}**; max image draws **{samp['max_image_draws_sim']}**",
            f"- **No fg_boost** in weight construction.",
            "",
            "JSON: `experiments/ml_v3/phase022_readiness/v33_sampler_dry_run.json`",
            "",
            "## Task 3 — Acceptance criteria (exact V3 val baseline)",
            "",
            f"| Metric | Champion exact | V3.3 must beat / match |",
            f"|--------|----------------|-------------------------|",
            f"| Dice | **{acc['dice']:.10f}** | strictly greater |",
            f"| Precision | **{acc['precision']:.10f}** | ≥ (no worse) |",
            f"| Recall | **{acc['recall']:.10f}** | strictly greater |",
            f"| FP pixels | **{acc['fp_pixels']}** | controlled (≤ unless documented trade) |",
            "",
            "All five rule groups in `acceptance_criteria.json` are **jointly required**. No post-hoc precision relaxation.",
            "",
            "## Task 4 — Checkpoint & splits",
            "",
            f"- V3 SHA verified: **{summary['verify']['v3_checkpoint']['matches_manifest']}**",
            f"- Splits: train **{summary['verify']['splits']['train']}**, val **{summary['verify']['splits']['val']}**, test **{summary['verify']['splits']['test']}** (locked)",
            f"- Dataset audit errors: **{summary['verify']['dataset_audit'].get('errors', [])}**",
            "",
            "## Task 5 — Hardware",
            "",
            hw["recommendation"],
            "",
            f"V3 watcher: {stats_line(hw, 'V3')}",
            f"V3.2 watcher: {stats_line(hw, 'V3.2')}",
            "",
            "## V3.3 config",
            "",
            "`configs/training/cantarell_sos_small_slick_v33_PROPOSAL.yaml` — remains `PROPOSED_NOT_EXECUTED` until authorised.",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def stats_line(hw: Dict, key: str) -> str:
    s = hw.get("prior_runs", {}).get(key)
    if not s:
        return "n/a"
    return f"pauses={s.get('pauses')}, paused_s={s.get('paused_s')}, max_temp_c={s.get('max_temp_c')}"


def main() -> int:
    root = default_dataset_root()
    OUT.mkdir(parents=True, exist_ok=True)
    thresholds = audit_train_split(root)["thresholds_train_only"]

    lr = _lr_rationale()
    dry = _v33_dry_run(root, thresholds)
    acc = _acceptance_criteria()
    verify = _checkpoint_split_verify(root)
    hw = _hardware()

    target = dry["target_mix"]
    mass_ok = all(abs(dry["expected_mass"][k] - target[k]) < 0.002 for k in target)
    samp_ok = mass_ok and dry["mutually_exclusive_categories"]

    decision = (
        "**CONDITIONAL GO** — V3.3 experiment is **scientifically ready** (sampler dry-run + splits + exact acceptance criteria documented). "
        "**Do not execute on laptop unattended.** "
        "**NO-GO to start training in Phase 0.22** (this phase). "
        "V3 remains champion until a future run satisfies **all** acceptance gates."
        if samp_ok
        else "**NO-GO** — sampler dry-run failed specification checks; fix before any train."
    )

    summary = {
        "lr_rationale": lr,
        "v33_dry_run": dry,
        "acceptance_criteria": acc,
        "verify": verify,
        "hardware": hw,
        "decision": decision,
    }
    (OUT / "lr_rationale.json").write_text(json.dumps(lr, indent=2), encoding="utf-8")
    (OUT / "v33_sampler_dry_run.json").write_text(json.dumps(dry, indent=2), encoding="utf-8")
    (OUT / "acceptance_criteria.json").write_text(json.dumps(acc, indent=2), encoding="utf-8")
    (OUT / "checkpoint_split_verify.json").write_text(json.dumps(verify, indent=2), encoding="utf-8")
    (OUT / "hardware_readiness.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
    (OUT / "phase022_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary)
    print(json.dumps({"report": str(REPORT), "decision": decision[:120]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
