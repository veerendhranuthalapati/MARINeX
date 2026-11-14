# ML V3 Phase 0.17 — Recall optimisation, error analysis and inference integration

**Date:** 2026-11-11  
**Phase 0.16 reference:** [ML_V3_PHASE016_DOMAIN_ADAPTATION_REPORT.md](./ML_V3_PHASE016_DOMAIN_ADAPTATION_REPORT.md)

**Scope:** Diagnostics and integration only — **no GPU training**, **no test-set tuning**, **no checkpoint modification**.

**Artifact root:** `experiments/ml_v3/cantarell_sos_finetune_v0/phase017_recall_optimization/`

---

## 1. Checkpoint integrity (Phase 1)

| Field | Value |
|-------|--------|
| Model ID | `marinex-unet-v3-cantarell` |
| Path | `experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt` |
| SHA256 | `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f` (verified) |
| Selected epoch | **15** (1-based) / index **14** |
| Architecture | U-Net, `in_channels=1`, `base_features=32` |
| Mask policy | `positive_if_gt0_v1` (not SOS ≥200) |
| Preprocessing | IMG-RGB ch0, `divide_by_255`, 256×256 tiles, overlap 64, mean stitch |
| Init SOS SHA | `b7e0c4c8…` (read-only, verified) |

Immutable manifest: `phase017_recall_optimization/v3_release_manifest.json`  
Copy: `artifacts/ml_v3/cantarell_v3_release_manifest.json`

---

## 2. Full validation performance (n=43, @ 0.50)

| Metric | **V3 fine-tuned** | **SOS zero-shot** (same val, same tiling) |
|--------|-------------------|-------------------------------------------|
| Micro Dice | **0.565** | 0.079 |
| Micro IoU | **0.394** | 0.041 |
| Precision | **0.435** | 0.041 |
| Recall | **0.806** | 0.999 |
| PR-AUC | **0.748** | 0.588 |
| Macro Dice | **0.562** | — |

CSVs: `validation_metrics_v3.csv`, `validation_metrics_zeroshot_sos.csv`

**Note:** Phase 0.16 **locked test** (22 images) remains frozen — Dice **0.748**, recall **0.623** @ 0.50 (not re-tuned here).

---

## 3. Thin / sparse slick error analysis (priority)

**Validation morphology tags** (multi-tag per scene):

| Tag | Images affected |
|-----|-----------------|
| `disconnected_multicomponent` | 43 |
| `partial_detection` | 31 |
| `small_slick` (GT FG &lt; 0.5%) | 20 |
| `low_pixel_recall` (&lt; 0.5) | 16 |

**Findings**

- Missed oil is concentrated in **low-prevalence** and **partially detected** scenes; not uniformly explained by tile seams alone.
- **Tiling audit:** synthetic 1 px line across seams — **100%** recall after mean stitch (`pass_line_visible: true`). Narrow-structure loss is **unlikely** to be dominated by stitch maths.
- Primary failure mode on val: **FN pixels** (19.4% FNR @ 0.50) while FP rate is low (2.9% FPR) — consistent with **conservative high-precision** behaviour after fine-tune; test split (0.16) shows even higher precision and lower recall.

JSON: `thin_slick_analysis.json`, `error_analysis.json`  
Galleries: `gallery/*.png` (SAR, GT, prob, bin, FP/FN overlay, FN heatmap)  
Dashboard: `dashboard.html`

---

## 4. Threshold sweep (validation only)

Thresholds: 0.15–0.80 (step 0.05). CSV: `threshold_sweep.csv`  
Plots: `plots/pr_curve_val.png`, `plots/threshold_performance_val.png`

| Threshold | Micro Dice | Precision | Recall |
|-----------|------------|-----------|--------|
| 0.15 | 0.412 | 0.266 | 0.914 |
| 0.35 | 0.499 | 0.351 | 0.861 |
| **0.50 (frozen)** | **0.565** | **0.435** | **0.806** |
| 0.65 | 0.673 | 0.640 | 0.709 |
| 0.75 | **0.706** | **0.834** | **0.611** |

### Operating profiles (validation)

| Profile | Result |
|---------|--------|
| **A — Frozen baseline** | threshold **0.50** (unchanged) |
| **B — High precision** (prec ≥ 0.90) | **Not feasible** on val sweep |
| **C — Balanced** (max micro Dice) | threshold **0.75**, Dice **0.706**, Prec **0.834**, Rec **0.611** |
| **D — High sensitivity** (prec ≥ 0.80) | Same as C on this sweep (0.75) |

**Interpretation:** Lowering threshold below **0.50** does **not** improve val micro Dice; recall gains are modest (e.g. 0.15 → recall 0.871 vs 0.806 @ 0.50) with precision collapse. **Threshold alone is not a substitute** for recall-focused training. Profiles C/D **reduce** recall vs 0.50 — they optimise Dice under precision pressure, not sensitivity.

**No test-set threshold selection.**

---

## 5. Proposed recall experiments (configs only)

| ID | Config | Intent |
|----|--------|--------|
| A | `phase017_exp_A_baseline_reprod_PROPOSAL.yaml` | Reproduction control |
| B | `phase017_exp_B_tversky_PROPOSAL.yaml` | Tversky β&gt;α (FN weight) |
| C | `phase017_exp_C_focal_tversky_PROPOSAL.yaml` | Hard-region emphasis |
| D | `phase017_exp_D_small_slick_sampler_PROPOSAL.yaml` | Boost small-FG tiles |
| E | `phase017_exp_E_boundary_PROPOSAL.yaml` | Boundary band auxiliary loss (design) |

**Recommended next run (when GPU available):** **D** or **B** single-factor first — not both simultaneously.

---

## 6. Experimental API integration

| Route | Purpose |
|-------|---------|
| `GET /api/v1/ml/cantarell-v3/experimental/info` | Model card |
| `POST /api/v1/ml/cantarell-v3/experimental/infer` | 600×800 Cantarell PNG, tiled scene infer |

- Model id: **`marinex-unet-v3-cantarell`**
- Status string: **EXPERIMENTAL — CANTARELL-ADAPTED MODEL**
- Default **`force_cpu=true`** on infer (laptop thermal safety)
- Production dual-pol and SOS VV routes **unchanged**

Code: `backend/app/api/v1/cantarell_v3_inference.py`, `ml/inference/cantarell_v3.py`  
Tests: `backend/tests/test_cantarell_v3_inference.py` — **2 passed**

---

## 7. Hardware / training policy (Phase 0.17)

- **No** prolonged GPU training in this phase.
- Phase 0.16 reference: 63 min, 319 pauses, 87°C peak — next experiment should target **cloud / cooled** host.

---

## 8. Recommendations

| Item | Verdict |
|------|---------|
| Lower threshold for deployment | **NO-GO** on val evidence alone (hurts Dice; does not fix sparse FN) |
| Recall-focused fine-tune (Experiment D or B) | **GO** — single change, same splits |
| Use V3 via experimental API on Cantarell-format PNGs | **GO** with disclaimer |
| Claim improved recall without new training | **NO-GO** |

---

## 9. Artifact index

| Path | Description |
|------|-------------|
| `phase017_summary.json` | Master summary |
| `v3_release_manifest.json` | Frozen release metadata |
| `threshold_sweep.csv` | Val sweep table |
| `gallery/` | 43 diagnostic panels |
| `dashboard.html` | Visual index |
| `api_integration_test.json` | API test record |

---

_Phase 0.17 complete — recall improvement deferred to controlled Phase 0.18+ training per proposals above._
