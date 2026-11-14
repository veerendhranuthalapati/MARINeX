# ML V3 Phase 0.21 — Comprehensive retrospective and V3.3 strategy

**Generated:** 2026-11-13T19:36:06.980177+00:00

**Read-only phase** — no training, no checkpoint mutation, no test-set use.

## 1. Executive summary

| Model | Val Dice @0.50 | Val Prec | Val Rec | FP px (val) | Status |
|-------|---------------:|---------:|--------:|------------:|--------|
| **V3 champion** | 0.5652 | 0.4352 | 0.8060 | 573,673 | FROZEN |
| V3.1 | 0.3472 | 0.2160 | 0.8839 | 1,759,390 | NO-GO |
| V3.2 | 0.5418 | 0.4275 | 0.7394 | 543,047 | NO-GO |

**V3 locked test (22, pre-recorded @0.50):** Dice **0.7476369623894036**, Prec **0.9342614176509656**, Rec **0.623157437567861** — not re-run.

## 2. Verified experiment matrix

| | V3 | V3.1 | V3.2 |
|--|-----|------|------|
| Init | SOS → finetune | V3 epoch-15 | V3 epoch-15 |
| LR | 1e-5 | 1e-5 | **5e-6** |
| Sampler | fg_boost 3.0 | v31 multiplicative boosts | **70/15/10/5** stratified |
| fg_boost active | yes | yes (+ small/thin) | **no** (precomputed weights) |
| Patience | 5 | 5 | 8 |
| Best epoch | 14 | 0 | 0 |
| Epochs ran | 20 | 6 | 9 |
| Loss | BCE+Dice | BCE+Dice | BCE+Dice |

Full JSON: `experiments/ml_v3/phase021_retrospective/experiment_comparison.json`

## 3. Val vs test precision gap (V3 only)

Measured split profiles (mask foreground fraction):

| Split | n | mean GT FG | median GT FG | sparse (<0.5%) | empty scenes |
|-------|---|-----------|--------------|----------------|--------------|
| Train | 108 | 0.0227 | 0.0098 | 37 | 0 |
| Val | 43 | 0.0266 | 0.0060 | 20 | 0 |
| Test (locked) | 22 | 0.0109 | 0.0023 | 16 | 0 |

- Test mean GT FG (**0.0109**) is lower than val (**0.0266**) — test scenes are sparser on average.
- At threshold 0.50, V3 val shows **higher recall / lower precision** than test (V3 val pred FG **~0.049** vs test mean pred FG **~2%** per Phase 0.16 report). Higher precision on test is **consistent with** fewer false-positive ocean pixels when slicks are sparser and scenes with large compact slicks dominate test FN budget — not contradictory without evidence of bug.
- Measured: val precision **0.435** vs frozen test precision **0.934** @ same threshold.

## 4. V3.1 root cause (verified)

- Small-tile mass (morph bucket): V3 **54.6%** → V3.1 **63.2%**
- Negative+hard neg mass proxy: V3 neg **28.2%** → V3.1 **22.1%**
- FG coverage/draw: V3 **0.03407** → V3.1 **0.03594**
- Config: `fg_boost=3.0` + `small_component_boost=2.25` + `thin_component_boost=1.75` @ LR **1e-5**
- Effect: immediate val Dice collapse; FP **~3×**; recall rose via over-segmentation (`mean_pred_fg` ≫ GT).

## 5. V3.2 root cause (verified)

- Implementation: **70/15/10/5** mutually exclusive mixer; **`no_fg_boost: true`** in weights code (config.json still lists legacy fg_boost fields — inactive for precomputed weights).
- LR **5e-6**, patience **8**, init V3 SHA verified.
- Best epoch **0** (post one epoch): val Dice **below** frozen V3; recall **down** vs V3; FP controlled.
- NO-GO: failed primary objective (Dice/recall vs V3), not FP explosion.

## 6. Paired validation @ 0.50

Identical preprocessing, tiling, threshold **0.50**, 43 scenes (re-inferred read-only).

| | V3.1 vs V3 | V3.2 vs V3 |
|--|------------|------------|
| Scenes with recall ↑ and FP +500 px | **5** | **3** |
| Global FP | +1.19M px | −31k px |
| Global recall | +0.078 | **−0.067** |

V3.1 recall gains on **small_slick** tag scenes (+12 pts mean recall) cost **+733k FP px** on that tag alone. V3.2 did **not** repeat V3.1 FP catastrophe but **lost** global recall and micro-Dice vs V3.

Artifacts: `experiments/ml_v3/phase021_retrospective/paired_val_per_image.csv`, `paired_deltas_v31.json`, `paired_deltas_v32.json`

## 7. Tag-level behaviour

### `small_slick`
| Model | n | mean recall | mean prec | mean Dice | FP px |
|-------|---|-------------|-----------|-----------|-------|
| V3 | 20 | 0.539 | 0.680 | 0.421 | 350,324 |
| V3.1 | 20 | 0.661 | 0.690 | 0.519 | 1,083,529 |
| V3.2 | 20 | 0.573 | 0.679 | 0.471 | 316,970 |

### `thin_elongated`
| Model | n | mean recall | mean prec | mean Dice | FP px |
|-------|---|-------------|-----------|-----------|-------|

### `low_contrast`
| Model | n | mean recall | mean prec | mean Dice | FP px |
|-------|---|-------------|-----------|-----------|-------|

### `low_pixel_recall`
| Model | n | mean recall | mean prec | mean Dice | FP px |
|-------|---|-------------|-----------|-----------|-------|
| V3 | 16 | 0.240 | 0.861 | 0.350 | 1,721 |
| V3.1 | 9 | 0.270 | 0.842 | 0.378 | 2,919 |
| V3.2 | 13 | 0.301 | 0.844 | 0.411 | 2,923 |

### `partial_detection`
| Model | n | mean recall | mean prec | mean Dice | FP px |
|-------|---|-------------|-----------|-----------|-------|
| V3 | 31 | 0.602 | 0.881 | 0.661 | 119,323 |
| V3.1 | 32 | 0.653 | 0.861 | 0.709 | 15,906 |
| V3.2 | 41 | 0.610 | 0.752 | 0.586 | 472,649 |


## 8. Alternative techniques (desk research)

| Approach | Fit to observed errors | Risk |
|----------|------------------------|------|
| **A. Mild stratified sampling (V3.3)** | Targets val `small_slick` / `low_pixel_recall` without V3.1 FP blow-up | May under-shoot recall if too mild |
| **B. Tversky (β>0.5)** | Would target FN pixels directly | V3.1 showed distribution shift alone destroys precision; adding loss change is 2nd variable |
| **C. Focal Tversky** | Sparse FN focus | Annotation noise / look-alike amplification on SAR |
| **D. Boundary loss** | Partial detection tag common; seams audit passed | Thin misses may be interior low confidence, not only boundaries |
| **E. Multi-scale / smaller stride** | Small components <50px in 256 tiles | Protocol change; compare only after V3.3 sampler exhausted |
| **F. Calibration / threshold** | Val sweep: 0.75 ↑ Dice ↓ recall — trade-off exists | **Do not tune test**; threshold frozen for champion |
| **G. Hard negatives** | V3.1 FP concentrated in wet look-alikes | Prefer **targeted hard-neg mining** over global neg down-weighting |

## 9. Success criteria (next candidate)

- Val micro Dice **> 0.565**
- Val precision **≥ 0.435 − 0.02**
- Val recall **> 0.806**
- Small-slick tag recall ↑ on val tags without FP pixel explosion
- **22-image test untouched until freeze**

## 10. V3.3 proposal (`PROPOSED_NOT_EXECUTED`)

YAML/JSON: `phase021_retrospective/v33_proposal.json`

- Sampler: **92/5/2/1** mild stratified, no fg_boost
- LR: **3e-6**, patience **12**, min epochs **8**
- Loss: **unchanged** BCE+Dice (Tversky deferred unless V3.3 sampler-only fails)

## 11. Recommendation

**NO-GO** to promote V3.1/V3.2. **CONDITIONAL GO** to execute **V3.3** (single-axis mild sampler + LR 3e-6) on cooled/cloud GPU after user authorisation; keep V3 champion until V3.3 beats val Dice with precision guard.

**Champion remains V3.** Authorise V3.3 **sampler-only** trial on stable GPU when ready — not in this phase.