# ML V2 Phase 0.14 — External Sentinel-1 generalisation (Cantarell 2020)

**Date:** 2026-11-09  
**Model:** Frozen SOS VV U-Net — `checkpoint_best.pt`  
**SHA256:** `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468`  

**Evaluation class:** **EXTERNAL CANTARELL TEST** — not INTERNAL SOS PATCH VALIDATION.

---

## 1. Dataset provenance

| Field | Value |
|-------|--------|
| Name | Oil Spill Segmentation Dataset (800×600) |
| Region | Cantarell, Gulf of Mexico |
| Sensor | Sentinel-1 C-band (SAR-derived tiles) |
| Period | Jan–Sep 2020 |
| Triplets | 173 (800×600) |
| Repository | [Garcia-INPE/oilspill-detection-dataset](https://github.com/Garcia-INPE/oilspill-detection-dataset) |
| Concept DOI | [10.5281/zenodo.22214144](https://doi.org/10.5281/zenodo.22214144) |
| Version DOI | [10.5281/zenodo.22728926](https://doi.org/10.5281/zenodo.22728926) |
| License | **CC BY 4.0** (verify attribution when publishing) |
| Local root | `MARINEX_DATA_ROOT/external_validation/cantarell_2020/` |
| Archive | `oilspill-detection-dataset_20260912-1b9a62c.zip` |
| Archive MD5 | `6ccf0b2c83b3958527e15e34c8c4d5b1` |
| Splits (official) | train **108** / val **43** / test **22** (scene-grouped) |

Manifest: `phase014_external_validation/dataset_provenance.json`

**Isolation:** not merged into SOS training trees or REAL_S1_V1.

---

## 2. Input compatibility audit

### Representations inspected

| Asset | Finding |
|-------|---------|
| `IMAGES/IMG-RGB` PNG | uint8, 600×800, RGB **channels identical** on all 55 audited val+test tiles (max Δ=0) |
| `RASTER/IMG-TIFF/8-BIT` | **Not equivalent** to RGB0 (mean \|Δ\| ≈ 0.99–11.5 on audit tiles) |
| `RASTER/IMG-TIFF/16-BIT` | Not SOS uint8 contract — **not used** |
| Masks `LABELS-1D` | Values **{0,1,2}** — benchmark uses **mask > 0** as slick (see dataset card) |

### Decision (defensible compatibility)

**Use `IMAGES/IMG-RGB` PNG, channel 0, `divide_by_255`** — same mechanical contract as frozen SOS inference (no RGB averaging across differing channels; channels are identical).

**Quantitative evaluation permitted** — with explicit caveats that pixel distributions and geographic domain differ from DeepSAR SOS training patches.

Full audit: `phase014_external_validation/input_compatibility_audit.json`

---

## 3. Tiling methodology

| Parameter | Value |
|-----------|--------|
| Tile size | **256×256** (frozen model) |
| Overlap | **64 px** |
| Stride | 192 |
| Edge handling | **edge padding** to 256 (no whole-scene resize) |
| Stitching | **mean** of overlapping tile probabilities |
| GT alignment | 800×600 reconstructed mask vs 800×600 GT (**exact match**) |

Adapter code: `ml/evaluation/external/tiling.py`, runner: `scripts/ml_v2_phase14_external_validation.py`

---

## 4. Protocol

| Split | Use in Phase 0.14 |
|-------|-------------------|
| **TRAIN (108)** | **Not used** |
| **VAL (43)** | Adapter / I/O smoke only |
| **TEST (22)** | **Primary external metrics** @ threshold **0.50** |

No training, fine-tuning, or threshold selection on the 22-image test set.

Mask: `0=SEA`, `>0=SLICK` (matches repository baseline: positive class `mask > 0`).

---

## 5. Primary results — official TEST (n=22)

> **Small test set — high variance. Not production evidence.**

### Micro (global pixels) @ 0.50

| Metric | MARINeX frozen SOS VV | Published TinyUNet test* |
|--------|------------------------|-------------------------|
| **Dice** | **0.0256** | — |
| **IoU (slick)** | **0.0130** | **0.6049** (`iou_slick`) |
| Precision | 0.0130 | 0.9678 |
| Recall | 0.9991 | 0.6173 |
| FP pixels | 8,765,018 | — |
| FN pixels | 108 | — |
| GT fg prevalence | 0.0649 | — |
| Pred fg prevalence | 0.9265 | — |
| PR-AUC | 0.7664 | — |

\*From `pipeline_comparison.csv`, scope `test_split`, 22 tiles, same micro protocol.

### Macro (per-image mean) @ 0.50

| Macro Dice | Macro IoU |
|------------|-----------|
| **0.070** | **0.047** |

### Interpretation

The frozen SOS model **does not transfer** to Cantarell under frozen preprocessing: **near-total recall with catastrophic false-positive rate** (~84% FPR). This is **domain / radiometry / texture shift**, not SOS-internal underperformance (Dice **0.782** on 839 SOS val patches).

**Best single test tiles (patch Dice):** IMG_26_TILE_003 (**0.763**), IMG_26_TILE_001 (0.278).  
**Worst:** many tiles with Dice ≈ **0.001** (massive over-segmentation).

---

## 6. Threshold analysis (diagnostic on test — not for deployment)

| Threshold | Micro Dice | Micro Precision | Micro Recall |
|-----------|------------|-----------------|--------------|
| 0.25 | 0.0245 | 0.0124 | 0.9998 |
| **0.50** | **0.0256** | 0.0130 | 0.9991 |
| 0.75 | 0.0290 | 0.0147 | 0.9969 |

Raising threshold **slightly** reduces FPs but **does not** fix transfer; **default remains 0.50** per project rules.

CSV: `phase014_external_validation/test_threshold_sweep.csv`

---

## 7. Visual gallery

All **22** official test tiles:

`experiments/ml_v2/sos_vv_baseline_seed42/phase014_external_validation/gallery/test/<sample_id>.png`

Five panels: SAR, GT, prediction @0.5, overlay, probability heatmap.

---

## 8. Baseline comparison (same test population)

From dataset `pipeline_comparison.csv` (`test_split`, n=22):

| Method | IoU slick | Precision | Recall |
|--------|-----------|-----------|--------|
| TinyUNet (trained on this data) | 0.6049 | 0.9678 | 0.6173 |
| Hybrid Felzenszwalb+RF | 0.4587 | 0.7693 | 0.5319 |
| Classical Felzenszwalb | 0.3745 | 0.5484 | 0.5414 |
| **MARINeX SOS VV (frozen, zero-shot)** | **0.0130** | **0.0130** | **0.9991** |

MARINeX scores are **not comparable to training/val splits** on this dataset; only the **22-test** row above uses the same population.

---

## 9. API and application

External **800×600** scenes **do not** satisfy the experimental API contract (single **256×256** upload). Evaluation used the **tiling adapter** only — distinct from in-app patch inference.

Production and experimental single-patch APIs **unchanged**. Checkpoint **unchanged**.

---

## 10. Val split smoke (not generalisation)

| Val n=43 | Micro Dice @ 0.5 |
|----------|------------------|
| Adapter check | **0.079** |

Confirms pipeline runs; **not** reported as geographic transfer evidence.

---

## 11. External generalisation verdict

| Question | Answer |
|----------|--------|
| Geographic transfer Cantarell → frozen SOS VV? | **No meaningful transfer** on official test (micro Dice **0.026**) |
| Compatible input representation exists? | **Yes** — RGB PNG channel 0 + `divide_by_255` |
| Production ready from this test? | **No** |
| INTERNAL SOS val still authoritative for this model? | **Yes** (Dice **0.782** patch-val) |

**Object-level note:** polygon vector layers describe **labeled oil regions** per tile (385 polygons dataset-wide); connected-component counts on raster masks are **regions**, not vetted physical spill IDs.

---

## 12. Limitations

1. **22-image test** — unstable estimates; confidence intervals not computed.
2. **Zero-shot** — no Cantarell fine-tuning (by design).
3. **Tiled inference** on 800×600 vs native 256 SOS patches at training.
4. **SOS vs Cantarell** radiometry and class priors differ strongly.
5. Threshold sweep on test is **diagnostic only**.

---

## 13. Artifacts & reproduction

```powershell
# From repo root (CPU preferred)
& .venv\Scripts\python.exe scripts\ml_v2_phase14_external_validation.py --device cpu
```

| Artifact | Path |
|----------|------|
| Summary JSON | `phase014_external_validation/phase014_summary.json` |
| Provenance | `dataset_provenance.json` |
| Compatibility | `input_compatibility_audit.json` |
| Gallery | `gallery/test/*.png` |

---

## Scope distinction (required)

| Scope | Dice @ 0.5 (micro) | Meaning |
|-------|---------------------|---------|
| **INTERNAL SOS PATCH VALIDATION** (839 patches) | **0.782** | Model selection metric for frozen checkpoint |
| **EXTERNAL CANTARELL TEST** (22 scenes) | **0.026** | Independent geographic transfer experiment |
| **GEOGRAPHIC GENERALISATION EVIDENCE** | **Negative** | Requires domain adaptation or Cantarell-specific training |

---

_No training. No checkpoint modification. Phase 0.14 complete._
