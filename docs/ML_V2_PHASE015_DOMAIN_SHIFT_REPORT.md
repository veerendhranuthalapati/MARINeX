# ML V2 Phase 0.15 — Domain-shift diagnostics and controlled adaptation (design only)

**Date:** 2026-11-09  
**Model:** Frozen SOS VV U-Net — `experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt`  
**SHA256 (verified):** `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468`  
**Phase 0.14 reference:** [ML_V2_PHASE014_EXTERNAL_VALIDATION_REPORT.md](./ML_V2_PHASE014_EXTERNAL_VALIDATION_REPORT.md) (frozen zero-shot @0.50 on Cantarell test)

**Execution:** CPU inference only (~119 s compute in summary); **no training**, **no GPU training**, **no checkpoint writes**.

**Runner:** `scripts/ml_v2_phase15_domain_shift.py`  
**Artifacts:** `experiments/ml_v2/sos_vv_baseline_seed42/phase015_domain_shift/`

---

## Executive summary

| Finding | Implication |
|---------|-------------|
| Cantarell uint8 imagery is **darker** (train mean **68.7** vs SOS train **97.9**) with similar dynamic range but **higher saturation** on val/test | Radiometric domain shift; not fixed by test-set normalisation (forbidden) |
| Pooled test **median probability 0.895** vs **~1.1%** GT foreground pixels | Model logits are globally **biased high** on Cantarell texture — classic **over-segmentation** |
| Tiling round-trip on synthetic fields: **0** reconstruction error | Stitching is **not** the primary failure mode |
| Val-only threshold sweep to **0.95**: Dice **0.149**, precision **0.081**, recall **0.965** | **Threshold calibration alone cannot rescue** zero-shot Cantarell (not domain adaptation) |
| TinyUNet baseline **IoU ~0.605** on same test pixels | **Informational only** — different training, geometry, and channel contract |
| **GO** for **proposed** fine-tune in **new** directory from frozen SOS init; **NO-GO** for deployment / threshold-only fix |

---

## 1. Preservation statement

Unchanged in this phase:

- SOS `checkpoint_best.pt` (SHA verified)
- REAL_S1_V1, production dual-pol, Phase 0.9 / 0.13 / 0.14 artifacts
- Zero-shot external metrics @ **0.50** on 22-test (Phase 0.14)

---

## 2. Input distribution comparison

**Method:** Channel-0 uint8 pixels pooled per split; up to **2M** subsampled pixels per source; **no** normalisation using test statistics.

**Comparable representation:** Cantarell `IMG-RGB` (channels identical) ch0, same mechanical contract as Phase 0.14; SOS 256×256 DeepSAR display PNGs ch0. Not compared: Sigma0 dB, 16-bit TIFF, or resize-to-256 full-scene (would break SOS training contract).

### Summary statistics

| Source | n images | Spatial size | Mean | Std | Median | P95 | Sat. frac. | Near-0 frac. |
|--------|----------|--------------|------|-----|--------|-----|------------|--------------|
| SOS train | 3354 | 256×256 | 97.94 | 51.47 | 91 | 191 | 0.0048 | 0.0038 |
| SOS val | 839 | 256×256 | 83.74 | 47.69 | 75 | — | 0.0031 | 0.0014 |
| Cantarell train | 108 | 800×600 | 68.69 | 47.48 | 55 | 166 | 0.0072 | 0.0052 |
| Cantarell val | 43 | 800×600 | 70.68 | 57.18 | 57 | — | 0.0129 | 0.0001 |
| Cantarell test | 22 | 800×600 | 59.62 | 40.52 | 49 | — | 0.0152 | ≈0 |

**Train mean shift (SOS − Cantarell):** **29.2** DN (Cantarell darker). Near-zero fractions are similar; Cantarell val/test show **more saturated** pixels (up to ~1.5%).

**Geometry / processing notes (metadata-limited):**

| Dimension | SOS | Cantarell |
|-----------|-----|-----------|
| Patch size at train | 256×256 tiles | Full 800×600 scenes in official baseline |
| Polarisation contract | VV display, 1-ch `/255` | Sentinel-1 SAR RGB display, ch0 only for MARINeX |
| Inference on Cantarell | 256 tiles, 64 px overlap, mean stitch | TinyUNet: full frame, 3×RGB |

Histogram overlay: `phase015_domain_shift/plots/input_histogram_compare.png`  
Full tables + 64-bin histograms: `phase015_summary.json` → `input_distribution`

**Rendering / contrast:** Both are uint8 display products, not raw backscatter; Cantarell’s histogram is **left-shifted** with a heavier tail toward bright values on some val tiles (higher sat. fraction). No evidence that SOS-style global stretch was applied to Cantarell before inference.

---

## 3. Output distribution (22 test images)

**Source:** Fresh CPU tiled inference (same protocol as Phase 0.14); probabilities saved under `saved_prob_maps/test/*.npz`.

### Global (pooled pixels, n=22)

| Quantity | Value |
|----------|-------|
| Mean probability | **0.773** |
| Median probability | **0.895** |
| P25 / P75 / P95 | 0.733 / 0.977 / 0.997 |
| Mean GT foreground @ 0.5 rule | **~1.09%** |
| Mean predicted foreground @ 0.50 | **~84.1%** |

**Interpretation:** The model assigns **high** confidence to most water/texture pixels. At 0.50, predicted oil area is **~77×** the mean GT oil prevalence — explains Phase 0.14 recall **≈1.0** and precision **≈0.013**.

**Per-image:** 20/22 scenes have recall **≥0.99** at 0.50; only **IMG_26_TILE_001** and **IMG_26_TILE_003** show comparatively low mean probability (still mixed precision). Typical pattern: `pred_fg_fraction_0_5` between **0.85–1.0** while `gt_fg_fraction` is **0.05–0.65%** on many tiles.

**Visualisations (5-panel):** `phase015_domain_shift/output_analysis/test/{sample_id}.png`  
(SAR | GT | probability | binary@0.5 | overlay)

Probability histogram: `plots/test_probability_histogram.png`  
Detail: `phase015_summary.json` → `test_output_distribution`

**Why so many non-oil pixels?** Combined **radiometric/texture domain shift** + **class prior mismatch** (SOS patches contain more oil context per 256×256 window than sparse Cantarell slicks). The network’s SOS decision boundary does not transfer; raising threshold on val barely moves precision into usable range (see §5).

---

## 4. Tiling and reconstruction audit

| Check | Result |
|-------|--------|
| Windows on 800×600, tile 256, overlap 64 | **12** tiles (coordinates logged) |
| Padding | Edge pad to 256 (`extract_tile_padded`) |
| Blend | Uniform average of overlapping contributions |
| Synthetic **gradient** round-trip | max \|error\| = **0** |
| Synthetic **checker** round-trip | max \|error\| = **0** |

**Conclusion:** **PASS** — no shift, duplication, or blend artefact detected in the adapter (`ml/evaluation/external/tiling.py`, shared infer: `ml/evaluation/external/scene_infer.py`).

---

## 5. Threshold diagnostics (Cantarell val, n=43)

**Splits:** Validation only. Test **22** not used. Frozen zero-shot headline metrics remain Phase 0.14 @ **0.50**.

| Threshold | IoU | Dice | Precision | Recall |
|-----------|-----|------|-----------|--------|
| 0.35 | 0.038 | 0.073 | 0.038 | 0.999 |
| **0.50** | **0.041** | **0.079** | **0.041** | **0.999** |
| 0.65 | 0.047 | 0.089 | 0.047 | 0.999 |
| 0.75 | 0.053 | 0.100 | 0.053 | 0.998 |
| 0.85 | 0.062 | 0.117 | 0.062 | 0.992 |
| 0.90 | 0.073 | 0.135 | 0.073 | 0.981 |
| 0.95 | 0.080 | 0.149 | 0.081 | 0.965 |

**Best val Dice** in this sweep: **0.95** — still far below SOS internal val (~0.78) or TinyUNet test IoU (~0.61). **Threshold adjustment is calibration, not adaptation**; it cannot close the domain gap without destroying recall or leaving precision unusable.

---

## 6. TinyUNet protocol verification

| Criterion | TinyUNet (dataset repo) | MARINeX zero-shot |
|-----------|-------------------------|-------------------|
| Train 108 / val 43 / test 22 | Yes (`splits/train.csv`, etc.) | N/A (no Cantarell training) |
| Val for model selection | Yes (`evaluate()` each epoch) | N/A |
| Test 22 untouched in training | Yes (`test.py` only at benchmark) | Yes (metrics only) |
| Mask rule | `mask > 0` slick | Same |
| Input | Full **800×600**, **3×RGB** `/255` | **1×** ch0, **256 tiling**, mean stitch |
| Metrics | Global micro IoU (slick) | Same metric definition @ 0.5 |

**Equivalent protocol?** **No.**

**Direct numeric comparison retained?** **Informational only** (same test pixels; TinyUNet **trained** on Cantarell; MARINeX **frozen SOS**). Published benchmark IoU on test slick: **~0.605** (`pipeline_comparison.csv` under dataset root).

---

## 7. Controlled domain adaptation — proposed experiment

**Status:** `PROPOSED_NOT_EXECUTED`  
**Config file:** `configs/training/cantarell_sos_vv_finetune_PROPOSAL.yaml`  
**Output directory (new only):** `experiments/ml_v2/cantarell_sos_finetune_v0/`

| Arm | Description |
|-----|-------------|
| **A** | Phase 0.14 frozen zero-shot @ 0.50 |
| **B** | Fine-tune from SOS `checkpoint_best.pt` (copy weights; never overwrite original) |
| **C** | TinyUNet published baseline (same test split, if reproducing their train script) |

**Design constraints:**

- Official **108 / 43 / 22** scene-grouped splits; verify no tile leakage across splits.
- **Val-only** threshold tuning; test 22 for final report once after training.
- **Low LR** `1e-4`, encoder **0.1×**, batch **2**, max **20** epochs, early stop **5**, conservative aug (horizontal flip).
- **Preprocessing:** Continue ch0 `/255` + train-time 256 tiling aligned with SOS contract until a **signed-off** radiometric strategy emerges from this audit (do **not** invent ad-hoc test-normalised pipelines).
- **AMP off** for stability; thermal supervisor if running locally.

**Comparators:** Document side-by-side micro metrics @ 0.50 and val-selected threshold (disclosed separately from zero-shot 0.50).

---

## 8. Hardware recommendations

| Context | Recommendation |
|---------|----------------|
| Phase 0.15 | **CPU** inference (completed) |
| Local RTX 3060 laptop | **Do not train** until thermal latch / cooling validated (prior **94°C** emergencies) |
| Fine-tune execution | **External cloud GPU** (e.g. T4/A10), batch ≤2, `configs/gpu_safety.yaml` supervisor, monitor thermals |

---

## 9. GO / NO-GO decision

| Decision | Verdict |
|----------|---------|
| Deploy frozen SOS on Cantarell | **NO-GO** |
| Fix via threshold only | **NO-GO** (val precision still ~8% at 0.95) |
| Proceed to **controlled fine-tune** (new ckpt dir, SOS init) | **GO** — after **safe GPU** environment |
| Change radiometry before fine-tune | **CONDITIONAL** — document proposal; no test-set stats |

**Scientific objective for Phase 0.16+:** Execute experiment **B** under the proposal YAML, reproduce or contrast **C** under equivalent **inference** geometry where possible (e.g. same tiling for fair A/B), and re-report test **22** @ **0.50** plus val-tuned secondary metrics.

---

## Artifact index

| Artifact | Path |
|----------|------|
| Summary JSON | `experiments/ml_v2/sos_vv_baseline_seed42/phase015_domain_shift/phase015_summary.json` |
| Test probability maps | `.../saved_prob_maps/test/*.npz` |
| Diagnostic panels | `.../output_analysis/test/*.png` (22) |
| Input / prob plots | `.../plots/input_histogram_compare.png`, `test_probability_histogram.png` |
| Fine-tune proposal | `configs/training/cantarell_sos_vv_finetune_PROPOSAL.yaml` |

---

## Phase gate

| Gate | Status |
|------|--------|
| Domain-shift diagnostics complete | **PASS** |
| Training / fine-tune executed | **NOT RUN** (by design) |
| Frozen checkpoint integrity | **PASS** |
