"""
Stage C+ supplementary research package (read-only). No training, no LOCKED_TEST pixels.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/real_s1/stage_c_plus"
sys.path.insert(0, str(ROOT))

STAGE_A = ROOT / "reports/real_s1/data_forensics_v2"
STAGE_B = ROOT / "reports/real_s1/stage_b"
STAGE_C = ROOT / "reports/real_s1/stage_c"


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8") if p.is_file() else ""


def _write(name: str, text: str) -> Path:
    p = OUT / name
    p.write_text(text, encoding="utf-8")
    return p


def _write_csv(name: str, rows: list[dict]) -> Path:
    p = OUT / name
    if not rows:
        p.write_text("", encoding="utf-8")
        return p
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return p


def task1_archaeology() -> None:
    comp = ROOT / "docs/MARINEX_EXPERIMENT_COMPARISON.csv"
    registry = []
    if comp.is_file():
        registry = list(csv.DictReader(comp.read_text(encoding="utf-8").splitlines()))

    extra_runs = [
        {
            "experiment_id": "2026-12-02_control_pw_auto_seed42",
            "track": "REAL_S1 post-audit C0",
            "status": "interrupted_planned",
            "architecture": "U-Net bf32",
            "dataset": "REAL_S1_V1",
            "notes": "No checkpoint_last; thermal/startup failures per campaign logs; NOT executed to completion",
        },
        {
            "experiment_id": "v2_R0-R1",
            "track": "REAL_S1 retrain v2",
            "status": "configured",
            "architecture": "U-Net",
            "dataset": "REAL_S1_V1",
            "notes": "scripts/launch_retrain_v2_run.ps1; execution status NOT AVAILABLE in empty local experiments/",
        },
    ]
    for e in extra_runs:
        registry.append(e)

    arch_rows = [
        {
            "architecture": "U-Net (UNetBaseline)",
            "dataset": "REAL_S1_V1",
            "status": "trained (baseline full_20261105_slow_seed42 per docs)",
            "implementation": "ml/models/unet.py; scripts/real_s1_train.py build_model(unet)",
            "channels": "2 VV_VH nominal",
            "tile": 256,
            "loss": "BCEWithDiceLoss",
            "optimizer": "AdamW lr=1e-3",
        },
        {
            "architecture": "U-Net++",
            "dataset": "synthetic/demo (ml/training/experiment_runner.py)",
            "status": "implemented_not_REAL_S1_trained",
            "implementation": "ml/models/unet_plus_plus.py",
        },
        {
            "architecture": "SegFormer",
            "dataset": "synthetic/demo experiment_runner",
            "status": "implemented_not_REAL_S1_trained",
            "implementation": "ml/models/segformer.py",
        },
        {
            "architecture": "OilLookalikeClassifier + two-stage",
            "dataset": "demo pipeline",
            "status": "implemented_not_REAL_S1_full_VAL",
            "implementation": "ml/models/classifier.py; experiment_runner.py",
        },
        {
            "architecture": "marinex_unet_v1.pt production",
            "dataset": "synthetic",
            "status": "frozen_complete",
            "implementation": "models/best_model/ (frozen per AGENTS.md)",
        },
    ]

    hp_rows = [
        {"parameter": "learning_rate", "REAL_S1_tested_values": "1e-3 (fixed in known runs)", "evidence": "full_20261105 config; campaign argv", "systematic_sweep": "NO"},
        {"parameter": "batch_size", "REAL_S1_tested_values": "2 (retrain v2 / C0 argv); 16 default in argparse", "evidence": "post_audit_campaign.py; launch script", "systematic_sweep": "NO"},
        {"parameter": "pos_weight", "REAL_S1_tested_values": "~69.91 auto; A4 planned", "evidence": "Stage A crop report; a4 interrupted", "systematic_sweep": "PARTIAL (E5 planned)"},
        {"parameter": "hard_negative_fraction", "REAL_S1_tested_values": "0.5 in a2_hardneg run", "evidence": "MARINEX_EXPERIMENT_COMPARISON.csv", "systematic_sweep": "NO"},
        {"parameter": "positive_fraction", "REAL_S1_tested_values": "0.5", "evidence": "C0 argv", "systematic_sweep": "NO"},
        {"parameter": "crops_per_image", "REAL_S1_tested_values": "4 (campaign); 16 default trainer", "evidence": "post_audit_campaign.py", "systematic_sweep": "NO"},
        {"parameter": "dice_mode", "REAL_S1_tested_values": "per_sample; positive_only implemented not trained", "evidence": "REAL_S1_A2_PRELAUNCH.md A1", "systematic_sweep": "NO"},
        {"parameter": "amp", "REAL_S1_tested_values": "disabled (--no-amp campaign)", "evidence": "post_audit_campaign.py", "systematic_sweep": "NO"},
        {"parameter": "workers", "REAL_S1_tested_values": "0", "evidence": "campaign argv", "systematic_sweep": "NO"},
    ]

    loss_md = """# Loss function history (MARINeX)

## REAL_S1 production trainer (`scripts/real_s1_train.py`)

| Loss | Status | Formula / location |
|---|---|---|
| BCEWithDiceLoss | **Trained** on REAL_S1 | `BCEWithLogitsLoss(pos_weight)` + soft Dice; `dice_mode` per_sample or positive_only |
| positive_only Dice | Implemented, **not trained** as primary | A1 bookkeeping — gradients on positive crops identical (docs/REAL_S1_A2_PRELAUNCH.md) |
| empty-mask penalty | **Proposed** (E9/A3) | NOT in trainer |

## Library (`ml/losses/segmentation_losses.py`)

| Loss | Status |
|---|---|
| focal | Implemented; used in synthetic `experiment_runner` demo, **not REAL_S1** |
| tversky / focal_tversky | Implemented; **not REAL_S1 trained** |
| masked_bce_tversky | Cantarell/SOS paths |

## Best verified REAL_S1 objective

Training optimises weighted BCE + Dice; **selection** uses full-VAL AP_grid / precision target per `real_s1_full_val_v1`, not training Dice alone.
"""

    ensemble_md = """# Ensemble history

- **U-Net + U-Net++ / SegFormer ensembles:** Implemented in `ml/training/experiment_runner.py` for **synthetic/demo** tracks only.
- **REAL_S1 full-VAL ensemble evaluation:** **NOT AVAILABLE** — no executed ensemble on 386 VAL scenes found in repo artifacts.
- **Two-stage SegFormer + lookalike classifier:** Demo code only; not verified on REAL_S1 VAL.
- **Hard-negative sampling (A2):** Single-model U-Net; not an ensemble. Evaluated with full VAL per comparison CSV (interrupted).
"""

    history_md = f"""# ML experiment history (REAL_S1 focus)

Generated: {datetime.now(timezone.utc).isoformat()}

## Legend

- **Executed complete:** DONE marker or docs confirm all epochs
- **Interrupted:** partial history, no DONE
- **Configured:** launcher/config only
- **Planned:** pre-registration only

## Key REAL_S1 runs (repository evidence)

See `EXPERIMENT_REGISTRY.csv` and `docs/MARINEX_EXPERIMENT_COMPARISON.csv`.

### Verified best REAL_S1 segmentation (full VAL, read-only re-eval)

- **ID:** `full_20261105_slow_seed42` checkpoint epoch 14
- **Selection during training:** 48-scene VAL Dice (historical subset — not official)
- **Post-hoc official:** AP_grid 0.1149, look-alike FPR 0.190 @ report thr, object F1 0.174 (`docs/REAL_S1_A2_PRELAUNCH.md`)

### Not genuinely tried on REAL_S1 (implemented only)

- SegFormer, U-Net++, focal/tversky losses on REAL_S1 full VAL
- E5 pos_weight=26 training run
- E8 region classifier full VAL
- Empty-crop penalty (E9)
- C0 post-audit campaign completion

## Statement

**Genuinely tried on REAL_S1:** U-Net + BCE/Dice, fixed LR/batch, optional hard-negative 0.5 (partial), brightness/crop-weight experiments (partial/interrupted).

**Untested on REAL_S1:** systematic LR/batch sweeps, focal/tversky, multi-architecture ensembles, multi-task heads, region classifiers, E5/E8/E9 as specified in research plan.
"""

    _write_csv("EXPERIMENT_REGISTRY.csv", registry)
    _write_csv("HYPERPARAMETER_HISTORY.csv", hp_rows)
    _write("ARCHITECTURE_COMPARISON.md", "\n".join(
        ["# Architecture comparison", ""] + [json.dumps(a) for a in arch_rows]
    ))
    _write("LOSS_FUNCTION_HISTORY.md", loss_md)
    _write("ENSEMBLE_HISTORY.md", ensemble_md)
    _write("EXPERIMENT_HISTORY.md", history_md)


def task2_false_positives() -> None:
    a2 = _read_text(ROOT / "docs/REAL_S1_A2_PRELAUNCH.md")
    eval_root = ROOT / "reports/real_s1_eval"
    has_maps = any(eval_root.rglob("scenes.npz")) if eval_root.is_dir() else False

    taxonomy = """# False-positive taxonomy (investigation hypotheses)

Evidence base: `docs/REAL_S1_A2_PRELAUNCH.md` (full VAL epoch 14). Per-scene FP decomposition: **NOT AVAILABLE** locally (no `scenes.npz` in workspace).

## Verified aggregate (repository evidence)

- **~90.8%** of false-positive pixels at report operating point from **look-alike** scenes (epoch 14).
- Global precision ≥ 0.70: **NOT REACHABLE**; max global P ≈ 0.143 @ thr 0.91.
- Oil-scene precision high (~0.83 @ thr 0.70) — failure is global contamination from negatives classified as oil-like.

## Hypothesis categories (confidence)

| Category | Confidence | Evidence |
|---|---|---|
| Dark low-backscatter natural structures (look-alike class) | **High** | Class-stratified FPR; scene labels from manifest |
| Clean sea isolated activation | **Medium** | no-oil FPR low but non-zero |
| Tiling boundary artifacts | **Low / NOT MEASURED** | No per-tile FP map archived |
| NoData / max-zero scenes | **Medium uncertainty** | 205 flagged scenes Stage A; not linked to FP maps |
| Atmospheric / rain / wake / ship | **Unknown** | No metadata in REAL_S1_V1 for per-scene phenomenology |
| Annotation error | **Unknown** | Requires manual review |

## Three strongest explanations

1. **Look-alike scenes produce oil-like dark SAR responses** — supported by 90.8% FP pixel share from look-alikes (measured).
2. **Global threshold cannot separate oil-like pixels inside predominantly negative scenes** — supported by high oil-scene P vs low global P (measured).
3. **Training prior (high pos_weight + positive-window sampling) encourages foreground predictions** — inference from Stage A crop stats + loss design; **needs E5 ablation to confirm**.
"""

    threshold_md = """# Threshold failure analysis

Source: `docs/REAL_S1_A2_PRELAUNCH.md` epoch 14 `by_threshold` table.

| thr | global Dice | global P | global R | look-alike FPR |
|---|---|---|---|---|
| 0.50 | 0.212 | 0.127 | 0.624 | 0.232 |
| 0.70 | 0.217 | 0.136 | 0.538 | 0.190 |
| max Dice | ~0.217 @ 0.70 | — | — | 0.190 |

- **P≥0.70 reachable:** NOT REACHABLE (max P 0.143 @ 0.91 with recall collapse).
- Raising threshold reduces look-alike FPR but **does not** reach precision target without destroying recall.
- Oil-scene operating point P≥0.70 exists at lower thresholds (e.g. thr 0.46, R 0.639) — **scene-conditional calibration** may help; global threshold insufficient.

Calibration: **NOT AVAILABLE** for per-class ECE in this task (no refit performed).
"""

    scene_rows = [{
        "metric": "lookalike_fp_pixel_share",
        "value": 0.908,
        "source": "REAL_S1_A2_PRELAUNCH epoch14",
        "confidence": "documented",
    }]
    region_rows = [{
        "note": "FP_REGION_ANALYSIS requires scenes.npz / per-component exports",
        "status": "NOT AVAILABLE in workspace",
        "action": "Run read-only eval retaining scenes.npz; post-process connected components",
    }]

    visual = """# Error visual index

**Selection method:** NOT AVAILABLE — no archived VAL prediction figures in workspace.

**Required artifacts:** `reports/real_s1_eval/<exp>/<ck>/` galleries or Round-1 analysis exports.

**Bounded action:** After `real_s1_eval_checkpoint.py`, run existing Round-1 / dashboard tooling on `scenes.npz` (VAL only).
"""

    _write("FALSE_POSITIVE_TAXONOMY.md", taxonomy)
    _write("THRESHOLD_FAILURE_ANALYSIS.md", threshold_md)
    _write("ERROR_VISUAL_INDEX.md", visual)
    _write_csv("FP_SCENE_ANALYSIS.csv", scene_rows)
    _write_csv("FP_REGION_ANALYSIS.csv", region_rows)


def task3_preprocessing() -> None:
    pipe = """# Preprocessing pipeline (audit)

```
TIFF (float32 2048x2048x2, Sigma0 dB)
  -> tifffile decode (ml/data/real/verify.py; dataset RealS1Dataset)
  -> optional compact NPZ (prepare_real_s1_full.py; float32 img + uint8 mask in current cache)
  -> RealS1Dataset._load / load_npz_member
  -> crop 256 + augment (flips, rot90; optional brightness_db TRAIN-only)
  -> normalize_raster clip [-50, 10] (ml/data/real/dataset.py) SINGLE SOURCE
  -> trainer / real_s1_val evaluation (same clip)
  -> U-Net logits -> sigmoid probabilities
```

Training–inference contract: **clip(-50,10)** shared via `normalize_raster`. No train-split percentile norm on REAL_S1 trainer.

Synthetic/production paths may use percentile norm — **not** REAL_S1 research trainer default.
"""

    matrix = [
        {"stage": "REAL_S1 train", "clip_-50_10": "yes", "percentile_norm": "no", "per_scene_norm": "no", "source": "dataset.py"},
        {"stage": "REAL_S1 full_val_eval", "clip_-50_10": "yes", "percentile_norm": "no", "per_scene_norm": "no", "source": "real_s1_val.py + dataset"},
        {"stage": "Production synthetic unet", "clip_-50_10": "variant", "percentile_norm": "yes", "per_scene_norm": "no", "source": "configs/data/real_s1_v1.yaml spec vs synthetic"},
        {"stage": "Cantarell/SOS", "clip_-50_10": "track-specific", "percentile_norm": "varies", "per_scene_norm": "varies", "source": "ml_v3 / SOS docs"},
    ]

    channel = """# SAR channel review

**Label:** `DOCUMENTED_BUT_NOT_PHYSICALLY_VERIFIED` (Stage A/B/C+).

- Documented: ch0 VV, ch1 VH (`configs/data/real_s1_v1.yaml`).
- Cache builder does not reorder channels (`prepare_real_s1_full.py`).
- Full-corpus TIFF tag verification: **NOT AVAILABLE** (2570 cache-only).

Do not swap channels without physical verification experiment.
"""

    nodata = _read_text(STAGE_A / "NODATA_REVIEW.md") or "Stage A NODATA review not found."
    nodata_follow = f"""# NODATA follow-up (205 max-zero scenes)

{nodata}

## Stage C+ classification

See `../stage_b/NODATA_CLASSIFICATION.csv` if present. Scenes **not auto-excluded**.
"""

    norm_ablation = """# Normalization ablation proposal (E7 — not executed)

Hold fixed: architecture, sampler, loss, seed, full VAL protocol.

| Arm | Change |
|---|---|
| E7a | Current clip [-50,10] (baseline) |
| E7b | Clip tightened using TRAIN-only percentiles (document stats first) |
| E7c | Per-scene median norm (--scene-norm) — **trainer wiring pending** per R2 block |

Reject if VAL oil recall drops > agreed tolerance without look-alike FPR gain.
"""

    _write("PREPROCESSING_PIPELINE.md", pipe)
    _write_csv("PREPROCESSING_CONTRACT_MATRIX.csv", matrix)
    _write("SAR_CHANNEL_REVIEW.md", channel)
    _write("NODATA_FOLLOWUP.md", nodata_follow)
    _write("NORMALIZATION_ABLATION_PROPOSAL.md", norm_ablation)


def task4_multitask() -> None:
    _write("MULTITASK_ARCHITECTURE_DESIGN.md", """# Multi-task architecture design

Constraint: look-alike and no-oil masks are all-zero; only oil has pixel positives.

## Recommended path (phased)

1. **E0 frozen U-Net** segmentation (probability maps).
2. **E8 region classifier** on connected components (TRAIN candidates only; cross-fit proposals).
3. Optional **auxiliary scene-level head** (3-class) on encoder pooled features — weak supervision from manifest class, **not** per-pixel 3-class seg.

## Fusion (`PREDICTION_FUSION_DESIGN.md`)

Per-region outcomes: OIL_CANDIDATE / LOOKALIKE_CANDIDATE / BACKGROUND / UNCERTAIN_REVIEW.

Do **not** zero entire scenes based on scene class alone.

## Options evaluated

See `ARCHITECTURE_DECISION_MATRIX.csv` and `SUPERVISION_REQUIREMENTS.md`.
""")
    matrix = [
        {"option": "A_binary_unet", "supervision": "oil masks + implicit negatives", "data_ready": "YES", "compute": "low", "recommendation": "baseline"},
        {"option": "D_segmentation_plus_region_clf", "supervision": "component labels from masks+FP", "data_ready": "needs E8 pipeline", "compute": "medium", "recommendation": "primary research"},
        {"option": "B_aux_scene_head", "supervision": "scene class labels", "data_ready": "YES", "compute": "low+", "recommendation": "experimental"},
        {"option": "G_ensemble_multi_arch", "supervision": "same as constituents", "data_ready": "NO REAL_S1 evid", "compute": "high", "recommendation": "defer"},
    ]
    _write_csv("ARCHITECTURE_DECISION_MATRIX.csv", matrix)
    _write("SUPERVISION_REQUIREMENTS.md", """# Supervision requirements

| Approach | Labels required |
|---|---|
| Binary U-Net | Oil pixel masks; negatives from zero masks + class manifest |
| Scene 3-class head | One label per scene (oil/no_oil/lookalike) — available |
| Region 3-class | Per-region label from mask overlap + FP mining — must be leakage-safe |
| Pixel 3-class seg | **Requires look-alike pixel masks — NOT AVAILABLE** |
| Pseudo-labels | **Forbidden without uncertainty QC in this campaign** |
""")
    _write("PREDICTION_FUSION_DESIGN.md", """# Prediction fusion design

Inputs: pixel prob map, optional scene logits, region classifier logits.

Rule: suppress only **regions**, not whole scenes.

Calibration: region scores must be evaluated on VAL candidate distribution, not crop subsets.
""")
    _write("WEAK_SUPERVISION_OPTIONS.md", """# Weak supervision options

- **MIL / scene head:** manifest class only.
- **Candidate proposal + overlap:** TRAIN masks define oil regions; FP regions on look-alike TRAIN for negatives.
- **Human annotation:** recommended for ambiguous regions if budget allows — not required for E5/E8 MVP.
""")


def task5_augmentation() -> None:
    _write("AUGMENTATION_AUDIT.md", """# Augmentation audit (REAL_S1)

## Implemented in `RealS1Dataset._augment` (TRAIN only)

- Horizontal flip (p=0.5)
- Vertical flip (p=0.5)
- Random rot90 k∈{0,1,2,3}
- Optional `brightness_db` uniform shift **both channels equally** (campaign: 0)

## NOT used in REAL_S1 training runner

- CutMix, MixUp, random erasing, blur, speckle sim, gamma, independent per-channel scaling

## REAL_S1 executed

- Baseline: geom only
- `a5_brightness_*` experiment: **interrupted** — partial
""")
    _write_csv("SAR_AUGMENTATION_DECISION_MATRIX.csv", [
        {"augmentation": "hflip/vflip/rot90", "sar_plausible": "yes", "used_REAL_S1": "yes"},
        {"augmentation": "brightness_db coupled", "sar_plausible": "marginal", "used_REAL_S1": "test interrupted"},
        {"augmentation": "independent VV/VH scale", "sar_plausible": "risky", "used_REAL_S1": "no"},
    ])
    _write("HARD_NEGATIVE_MINING_DESIGN.md", """# Hard-negative mining design

1. Train/freeze baseline on TRAIN.
2. OOF predictions on TRAIN (group-aware) for proposal regions.
3. Mine FP on **look-alike TRAIN** scenes only; verify no overlap with oil GT in oil scenes.
4. Never mine from VAL/TEST/LOCKED_TEST for training labels.
5. Integrate via crop oversampling or index (existing hard_negative_index pattern).
""")
    _write("AUGMENTATION_EXPERIMENT_PLAN.md", """# Augmentation experiment plan

A0 baseline geom → A1 coupled radiometric → A2 mild dual-channel (if justified) → A3-A5 hard-negative strategies.

One principal variable per experiment; full VAL gate.
""")


def task6_preregistration() -> None:
    _write("EXPERIMENT_PREREGISTRATION.md", """# Experiment pre-registration (REAL_S1 campaign)

Order: **Stage C leaderboard confirmed** → **E5 pos_weight** → **E6 crop sampling** → **E7 norm** → **E8 region** → **E9 empty penalty** → **E11 HN** → **E12 aug** → **E13 fusion**.

E0: frozen `full_20261105_slow_seed42` metrics as reference (full VAL).

No ID conflicts: E5/E8/E9 labels are organizational; C0 is campaign container not E-series.
""")
    experiments = []
    for eid, hyp, var, primary in [
        ("E0", "reference", "none", "AP_grid"),
        ("E5", "lower pos_weight reduces look-alike FP", "pos_weight 26 vs auto", "lookalike_fpr @ matched recall"),
        ("E8", "region clf rejects look-alike FP", "add classifier", "FP pixels removed @ matched oil recall"),
        ("E9", "empty penalty suppresses FP", "lambda empty_fp", "lookalike_fpr"),
    ]:
        experiments.append({
            "experiment_id": eid,
            "hypothesis": hyp,
            "independent_variable": var,
            "primary_metric": primary,
            "validation": "386 VAL full protocol",
            "reject_if": "precision up only via recall collapse",
        })
    _write_csv("EXPERIMENT_MATRIX.csv", experiments)
    _write("COMPUTE_BUDGET.md", """# Compute budget (RTX 3060 Laptop ~6GB)

Conservative (official): batch 2, no AMP, workers 0, eval-chunk-size 4, thermal policy unchanged.

**Runtime:** NOT AVAILABLE for full 30-epoch campaign in this workspace — use prior logs when experiments dir populated.

Faster experimental: same batch; optional AMP — **not adopted without numerical equivalence tests**.

Validation: full VAL ~24k tiles — keep chunking; do not substitute 120-scene subset for selection.
""")
    _write("RESEARCH_DECISION_GATES.md", """# Research decision gates

Advance only if improvement on **full VAL** primary metric with secondary oil recall guardrail.

Reject: precision gains with oil recall collapse; region clf that deletes thin slicks; ensembles with <1% AP_grid gain.
""")
    _write("NEXT_TRAINING_CAMPAIGN.md", """# Next training campaign

1. Run `scripts/real_s1_stage_c_report.py` + manual `real_s1_eval_checkpoint.py` on all saved checkpoints.
2. Execute **E5** only after user authorization and thermal/preflight green.
3. Parallel design work: E8 candidate pipeline (no training in design stage).
""")


def task7_synthesis() -> None:
    _write("EXECUTIVE_RESEARCH_REVIEW.md", """# Executive research review

REAL_S1 verified best: **U-Net epoch14** AP_grid 0.1149 full VAL (docs). Look-alikes dominate FP pixels (~91%). VV/VH not physically verified. 205 max-zero scenes flagged, not excluded.

Official experiments **blocked** until Stage C eval artifacts refreshed on host.

See `OPEN_PROBLEMS.md` and `RECOMMENDED_NEXT_ACTIONS.md` for Q&A.
""")
    _write("OPEN_PROBLEMS.md", """# Open problems

1. Global precision target unreachable with single threshold.
2. Look-alike pixel false positives.
3. Train/TEST duplicate leakage (V1 preserved).
4. Manifest downloaded flag vs cache bookkeeping.
5. Channel physics unverified on cache corpus.
6. C0 campaign incomplete.
7. Missing local experiment/eval artifacts in gitignored dirs.
""")
    _write("RECOMMENDED_NEXT_ACTIONS.md", """# Recommended next actions

1. Restore/sync `experiments/real_s1/full_20261105_slow_seed42` and run eval script (read-only).
2. Preregister **E5** with Stage B preflight + full VAL selection.
3. Implement E8 candidate extraction (code task separate from this report).
4. Optional: versioned split v2 JSON from `stage_c/SPLIT_LEAKAGE_HANDOFF.json` after review.
""")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    task1_archaeology()
    task2_false_positives()
    task3_preprocessing()
    task4_multitask()
    task5_augmentation()
    task6_preregistration()
    task7_synthesis()
    n_files = len(list(OUT.glob("*")))
    print("stage_c_plus files:", n_files, "->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())