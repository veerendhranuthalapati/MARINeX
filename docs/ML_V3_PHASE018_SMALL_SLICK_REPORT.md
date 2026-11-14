# ML V3.1 Phase 0.18 — Small-slick-aware training

**Generated:** 2026-11-12 (UTC)  
**Orchestrator:** `scripts/ml_v3_phase18_small_slick_v31.py`  
**Experiment dir:** `experiments/ml_v3/cantarell_sos_small_slick_v31/`  
**Locked test (22):** not used.

---

## Executive summary

Phase 0.18 changed **only** the training tile sampler (Experiment D: component-aware weights). All other V3 training hyperparameters, architecture, loss (masked BCE + Dice), augmentations, and splits were held constant. Fine-tuning started from the frozen V3 epoch-15 checkpoint.

**Decision: NO-GO / TRADE-OFF** — validation micro-recall increased (~0.806 → ~0.884 @ 0.50) but **micro-Dice and precision collapsed** (~0.565 → ~0.347; precision ~0.435 → ~0.216). False-positive pixel area rose sharply. **Do not freeze V3.1; keep V3 (`cantarell_sos_finetune_v0`) as the production baseline.** No 22-image test was run.

---

## 1. V3 preservation

| Item | Value |
|------|--------|
| Frozen V3 checkpoint | `experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt` |
| SHA256 (verified) | `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f` |
| Init epoch (0-based) | 14 (user “epoch 15”) |
| V3.1 dir | **new** — `experiments/ml_v3/cantarell_sos_small_slick_v31/` (V3 untouched) |

V3.1 best checkpoint SHA256: `97f5970354f509925cf16f6add17bff1fd230776ffb98b2da0c55479797c354d`  
V3.1 last checkpoint SHA256: `e52057ba044aa07f1d981f9d0985c15b510570d04a2f0ddb0a68b375c7b34f21`

---

## 2. Training-mask audit (108 train images, train-only thresholds)

Connected-component analysis: **3,140** slick components across 108 training scenes.

**Train-fitted category thresholds** (no val/test labels used):

| Rule | Value |
|------|--------|
| Small component | area ≤ **50** px (≈ p75 of component areas) |
| Thin component | aspect ≥ **3.5** and area ≤ **19** px (≈ p50) |
| Sparse scene | scene FG ≤ **0.5%** |
| Large scene | scene FG ≥ **5%** |

**Component category counts (components, not images):**

| Category | Count |
|----------|------:|
| small | 2,211 |
| medium | 595 |
| large_scene | 737 |
| sparse_scene | 358 |
| thin | 4 |

Artifacts:

- `phase018_small_slick/train_component_audit.json`
- `phase018_small_slick/train_components.csv` (per-component area, bbox, aspect, coverage, `image_id`)

---

## 3. Sampling methodology (only change vs V3)

**Baseline (V3):** `compute_sampler_weights` — foreground tiles × `fg_boost=3.0`, scene-normalised.

**V3.1:** `compute_sampler_weights_v31` — same `fg_boost`, plus per-tile multipliers when the tile window intersects train-threshold **small** or **thin** components:

- `small_component_boost = 2.25`
- `thin_component_boost = 1.75`
- `max_tile_boost = 4.5`
- Scene-normalised weights; 256×256 tiles, same overlap as V0.

**Static weight comparison** (1,296 training tiles):

| Stat | Baseline | V3.1 |
|------|----------|------|
| Mean weight (all tiles) | 7.72e-4 | 7.72e-4 |
| Mean weight (small-component tiles) | 1.087e-3 | 1.258e-3 |
| Uplift on small tiles | — | **1.16×** |

Per-tile weights: `phase018_small_slick/sampler_tile_weights_v31.csv`  
Comparison JSON: `phase018_small_slick/sampler_comparison.json`

**Per-image relative sampling mass** (sum of normalised tile weights; proxy for exposure — live draw counts were not persisted on this run; logging added for future runs in `sampler_draw_counts.json` via `ml_v3_phase16`):

Top images by aggregate tile weight (see `per_image_sampling_weight.json`): e.g. `IMG_01_TILE_001` (~4.2% of train mass), `IMG_11_TILE_002`, `IMG_16_TILE_002` — no single image exceeds ~4.2%, so domination by one scene was avoided at the weight-design stage.

---

## 4. Training protocol (unchanged except sampler)

| Setting | Value |
|---------|--------|
| Init | V3 `checkpoint_best.pt` (SHA above) |
| Loss | masked BCE + 0.5 × masked Dice (`loss_mode=bce_dice`) — **no Tversky** |
| LR / optimiser | 1e-5 AdamW |
| Batch size | 2 |
| Max epochs / patience | 20 / 5 |
| Seed | 42 |
| Selection metric | val micro-Dice @ 0.50 |
| AMP | off |
| Workers | 0 |

**Hardware (local RTX 3060 laptop):**

- Duration: **701.4 s** (~11.7 min), 6 epochs (early stop)
- GPU temp max: **88 °C**; thermal pauses: **36** (228.1 s paused under `configs/gpu_safety.yaml`)
- Status: **completed** (no emergency stop)

**Training curves** (`history.csv` / `epoch_history.json`):

| Epoch | train_loss | val micro-Dice | val precision | val recall | mean_pred_fg | GPU max °C |
|------:|-----------:|---------------:|--------------:|-----------:|-------------:|-----------:|
| 0 | 0.353 | 0.347 | 0.216 | 0.884 | 0.109 | 84 |
| 1 | 0.346 | 0.295 | 0.176 | 0.911 | 0.138 | 86 |
| 2 | 0.345 | 0.333 | 0.204 | 0.908 | 0.119 | 87 |
| 3 | 0.341 | 0.226 | 0.128 | 0.943 | 0.195 | 87 |
| 4 | 0.336 | 0.256 | 0.148 | 0.926 | 0.166 | 87 |
| 5 | 0.336 | 0.301 | 0.182 | 0.873 | 0.128 | 88 |

**Best epoch:** 0 (val micro-Dice 0.347) — already far below frozen V3 on the same val protocol, indicating rapid precision collapse under the new sampler despite identical loss and LR.

---

## 5. Validation (43 official val images, threshold 0.50 primary)

Same tiled scene inference for V3 frozen vs V3.1 best checkpoint.

| Metric | V3 (frozen) | V3.1 best |
|--------|------------:|----------:|
| Micro Dice | **0.5652** | 0.3472 |
| Micro IoU | **0.3940** | 0.2101 |
| Macro Dice | 0.5617 | 0.5926 |
| Precision | **0.4352** | 0.2160 |
| Recall | 0.8060 | **0.8839** |
| PR-AUC | **0.7456** | 0.6863 |
| False-positive rate | **0.0286** | 0.0876 |
| Mean predicted FG % | — | 0.109 (V3.1) vs GT 2.66% |

**False-positive area:** FP pixels @ 0.50 — V3 **573,647** vs V3.1 **1,759,438** (~3.1×).

### Strata recall (train-fitted labels on val scenes)

Current stratum tagger assigns `small_slick` if **any** component in the scene is below the small-area threshold; on this val set **all 43 images** fall in that bucket, so thin/large strata are not separately populated here. Within that pooled stratum:

| Stratum | V3 recall | V3.1 recall | V3 precision | V3.1 precision | n images |
|---------|----------:|------------:|-------------:|---------------:|---------:|
| small_slick (pool) | 0.806 | 0.884 | 0.435 | 0.216 | 43 |

Phase 0.17 val tags (20 small-slick cases, 16 low-pixel-recall) remain the reference for qualitative recall gaps; this run did not close them without unacceptable FP growth.

### V3.1 validation threshold sweep (val only)

Full CSV: `phase018_small_slick/threshold_sweep_v31.csv`. **No threshold** in 0.15–0.80 restored V3-level micro-Dice (~0.565); best sweep Dice ~0.459 @ 0.80 (recall ~0.815, still below V3 precision profile). Threshold-only recovery is insufficient for this checkpoint.

---

## 6. Error gallery

12 val diagnostic panels (GT vs V3.1 @ 0.50):

`experiments/ml_v3/cantarell_sos_small_slick_v31/phase018_small_slick/gallery/IMG_12_TILE_*.png`

Typical failure mode: **broad over-segmentation** (high recall, low precision), consistent with oversampling small-foreground tiles without a matching precision constraint in the loss.

---

## 7. Precision / recall trade-off and recommendation

| Criterion | Outcome |
|-----------|---------|
| Small/thin slick recall (val) | ↑ micro-recall, but with **large FP increase** |
| Precision | ↓↓↓ (unacceptable vs V3 test precision 0.934 target) |
| Overall segmentation quality (Dice) | ↓↓↓ |
| Freeze V3.1? | **No** |

**Recommendation:**

1. **Keep V3 frozen** as Cantarell baseline; do not promote V3.1.
2. If revisiting sampler-only ideas: **lower boosts** (e.g. &lt;1.1× small-tile uplift), or combine mild oversampling with **precision-aware checkpointing** / longer fine-tune at even lower LR after verifying epoch-0 val matches V3 when `num_steps=0`.
3. **22-image locked test:** deferred until a candidate beats V3 on val Dice **and** acceptable precision (per phase gate).
4. **Cloud GPU:** optional for longer stable runs if laptop thermals (88 °C, 36 pauses) limit reproducibility; not required to conclude NO-GO on this run.

Machine-readable summary: `phase018_small_slick/phase018_summary.json`.

---

## 8. Reproduce

```powershell
# Audit + sampler compare (CPU)
& ".venv\Scripts\python.exe" scripts\ml_v3_phase18_small_slick_v31.py

# Train (GPU; thermal policy)
& ".venv\Scripts\python.exe" scripts\ml_v3_phase18_small_slick_v31.py --train --skip-launch-wait

# Val compare only
& ".venv\Scripts\python.exe" scripts\ml_v3_phase18_small_slick_v31.py --eval-only
```
