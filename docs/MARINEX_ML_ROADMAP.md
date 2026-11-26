# MARINeX ML optimisation roadmap (evidence-based, read-only audit)

**Status:** Proposed plan only — **no training authorised by this document.**  
**Audit date:** 2026-11-26  
**Hardware budget assumption:** RTX 3060 Laptop 6 GB VRAM, thermal ceiling per `configs/gpu_safety.yaml` (do not raise emergency threshold).

---

## Executive sequencing

MARINeX runs **three ML tracks** that must not be conflated:

| Track | Role today | Primary bottleneck |
|-------|------------|------------------|
| **Synthetic U-Net** (`models/best_model/marinex_unet_v1.pt`) | Product demo / legacy champion | Domain gap to real Zenodo data |
| **REAL_S1_V1** (`scripts/real_s1_train.py`) | Research path to real dual-pol spills | Look-alike false positives + metric/eval hygiene |
| **Cantarell / SOS V3** (`experiments/ml_v3/`) | Finetuned 1-ch SOS benchmark | Small domain (22 test scenes); V3.3 not promoted |

**If you only fix one thing on the path to real-world spill detection:** reduce **look-alike pixel false positives** under a **full 386-scene VAL protocol** with **object-level reporting**. Architecture changes before that are lower priority.

---

## Immediate (0–2 weeks, mostly CPU / read-only)

| ID | Action | Research question | Success | Failure |
|----|--------|-------------------|---------|---------|
| R0 | Publish dataset **content-hash audit** on every split build (extend `scripts/audit_real_s1.py` to scan cache_index sha256 across splits) | Are there train/test byte duplicates? | 0 cross-split sha collisions or documented exceptions | Hidden duplicate invalidates TEST |
| R1 | Re-score **all saved REAL_S1 checkpoints** with `scripts/real_s1_eval_checkpoint.py` (already read-only) and archive CSV | What is true best ckpt under full VAL? | Single leaderboard under `real_s1_full_val_v1` | Still selecting on 48-scene Dice |
| R2 | **Harmonise reporting**: separate tables for global pixel / oil-scene / look-alike / object metrics | Do we avoid metric apples-to-oranges? | Dashboard enforces protocol tags | Mixed metrics in docs |
| R3 | Channel-order dossier: compile Zenodo + `original_tiff_metadata.json` + empirical contrast (ch1) | Is VV/VH order physically known? | Written verdict CONFIRMED or UNKNOWN | Silent swap in papers |
| R4 | Nodata/zero-dB map on 3020 cache (histogram only) | How much of ch0/ch1 is exact zero? | Fractions by class + inside oil masks | Zeros treated as signal |

---

## Short-term experiments (2–6 weeks, single-GPU sequential)

One independent variable per row. **LOCKED_TEST not used for selection.**

| ID | Experiment | Baseline | Variable | Budget | Primary metrics | Gate |
|----|------------|----------|----------|--------|-----------------|------|
| E0 | Current REAL_S1 best ckpt | — | — | 0 GPU train | Full VAL + object F1 | Reference row |
| E5 | pos_weight ≈ 26 vs 69.91 | E0 config | `pos_weight` only | 12–20 epochs | Global P/R + lookalike FPR + AP_grid | Lookalike FPR ↓ without oil recall collapse |
| E4 | `dice_mode=positive_only` | E0 | bookkeeping Dice | 12 epochs | Same as E0; train loss interpretable | Gradient unit test green (no metric claim required) |
| E3 | AdamW lr 3e-4 vs 1e-3 | E0 | LR schedule only | 12 epochs | AP_grid + lookalike FPR | Stable VAL not worse than E0 |
| A3 | Explicit empty-crop FP pressure (λ) | E0 | λ single value | 12 epochs | Lookalike FPR @ matched recall | λ too high → thin slick FN |
| E8-pilot | Region look-alike classifier | Frozen seg ckpt | classifier head only | CPU/GPU light | FP pixel reduction on look-alike VAL scenes | Scene-level rejector (forbidden) |

**Defer:** E9 larger architecture, E10 ensemble, SegFormer-scale models until E5/E8 show movement on lookalike FPR.

---

## Medium-term (6–12 weeks)

| Theme | Work | Depends on |
|-------|------|------------|
| Dataset v2 | Deduplicate by `image_sha256`; optional near-duplicate SSIM audit | R0 findings F007–F008 |
| Sampling v2 | Joint tuning of positive_window + hard-negative fraction with logged `sampling_epoch_*.json` | E5/E4 complete |
| Post-processing | Minimum area + morphological rules on VAL only | Object F1 baseline |
| Cantarell ↔ REAL alignment | Do not merge metrics; optional **separate** export of failure taxonomy | Different mask policies |
| Phase 0.26 (V3) | VAL threshold sweep for V3 only (user-advised earlier) | Independent of REAL_S1 retrains |

---

## Long-term research

- Acquisition-level grouping if Zenodo metadata ever exposes true scene IDs (today: **image product = group**, documented limitation).
- Dual-model deployment: synthetic fast path + REAL_S1 confirm path with explicit uncertainty.
- LOCKED_TEST one-shot evaluation after VAL-frozen threshold + checkpoint SHA register.
- Explainability: wire existing Grad-CAM stack to REAL_S1 2-ch tiled inference (read-only adapter first).

---

## Resource-aware calendar (one GPU)

```
Week 1: R0–R4 (CPU) + R1 checkpoint sweep (GPU inference only)
Week 2–3: E5 pos_weight (12 ep) → full VAL eval
Week 4–5: E8-pilot classifier (no seg retrain)
Week 6: E3 or A3 (one only) if E5 insufficient
Week 7+: Dataset v2 dedup + optional 12-ep confirm on cleaned split
```

Thermal: assume **~1 h train + ~45 min full VAL per epoch**; plan pauses into wall-clock (533 pauses observed on unrelated V3.3 run — treat as normal on this host). Run **one-variable** studies sequentially, not in parallel on this GPU.

---

## What not to do

- Do not tune on LOCKED_TEST or Cantarell test scenes for REAL_S1 models.
- Do not change five hyperparameters at once (pos_weight + architecture + loss + sampler + threshold).
- Do not promote models on **training Dice** or **48-scene VAL** alone.
- Do not assume Cantarell V3 test numbers imply REAL_S1 readiness.

---

## Deliverables from each experiment

- `config.yaml` with manifest/split/index sha256
- `history.csv` with full VAL columns
- `metrics.json` with `test_evaluated: false` until explicit test protocol
- Frozen checkpoint sha256 in `experiments/real_s1/<id>.integrity.json`
- One-page decision memo: **PROMOTE / REJECT / INCONCLUSIVE** with classification tag (CONFIRMED / SUSPECTED)