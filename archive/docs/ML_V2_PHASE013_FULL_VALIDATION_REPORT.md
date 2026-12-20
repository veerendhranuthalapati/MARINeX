# ML V2 Phase 0.13 — Full validation reconciliation

**Date:** 2026-11-09  
**Checkpoint:** `checkpoint_best.pt` — SHA256 `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468`  
**Phase 0.12 reference:** [ML_V2_PHASE012_INFERENCE_REPORT.md](../../docs/ML_V2_PHASE012_INFERENCE_REPORT.md) (preserved unchanged)

---

## Executive summary

| Metric source | Dice | IoU | Precision | Recall | Protocol |
|---------------|------|-----|-----------|--------|----------|
| **Epoch 3 (training log)** | **0.7822** | 0.6423 | 0.7190 | 0.8575 | Micro @ 0.5, 839 val patches |
| **Phase 0.13 recomputed (839)** | **0.7822** | 0.6423 | 0.7190 | 0.8575 | Same — matches exactly |
| **Phase 0.12 (10 patches)** | **0.631** | 0.461 | 0.603 | 0.662 | Micro @ 0.5, **cherry-picked hard cases** |

**Conclusion:** The metric **implementations are equivalent**. The gap is **not** caused by API bugs, mask-policy drift, or threshold mismatch. It is explained by **sample selection**: Phase 0.12 intentionally tested error-analysis patches (missed oil, false positives, boundaries), not the full validation distribution.

**Macro vs micro (full 839 @ 0.5):** macro Dice **0.670** vs micro Dice **0.782** — patch-level averaging is dominated by difficult low-coverage patches.

---

## Task 1 — Metric reconciliation

### Compared implementations

| Aspect | Training `validate_epoch` | Phase 0.12 script | Phase 0.13 |
|--------|---------------------------|-------------------|------------|
| Mask binarisation | `raw >= 200` → FG | Same (`preprocess_mask_array`) | Same |
| Ignore pixels | `valid = (0 \| >=200)` | Same | Same |
| Policy version | 0.8.0 | 0.8.0 | 0.8.0 |
| Threshold | 0.5 | 0.5 (default API) | 0.5 |
| Probability | `sigmoid(logits)` | API map or direct | `sigmoid(logits)` |
| Preprocessing | `divide_by_255`, RGB collapse | PNG → same path | `SosSentinelVvDataset` |
| Primary aggregation | **Global pixel (micro)** | **Global pixel on 10 patches** | **Global pixel on 839** |
| Dice / IoU | `pixel_metrics_from_counts` | `confusion_counts_masked` + same | Same |
| PR-AUC | All valid pixels (≤1.5M subsample) | Not computed on 10-patch | **0.8524** (full val) |

### Ten-patch recomputation from full run

Re-running the same 10 IDs through the full-val probability cache reproduces Phase 0.12 aggregate (**Dice 0.63118**) bit-for-bit within float noise — confirms no API metric bug in 0.12.

### What did **not** cause the discrepancy

- Different threshold (both 0.5)
- Different mask policy
- Per-image macro average reported as “full val Dice” (training uses **micro**)
- API probability handling for the 10-patch study (parity ≤ **4.2×10⁻⁴** max |Δp| when API CPU vs direct CUDA — see Task 5)

---

## Task 2 — Full 839-patch evaluation

**Manifest:** `training_manifest.json` **val** (839 patches). No train images. No sample removal.

### Micro (global pixel) @ threshold 0.50

| Metric | Value |
|--------|--------|
| **Dice** | **0.7822** |
| **IoU** | **0.6423** |
| **Precision** | **0.7190** |
| **Recall** | **0.8575** |
| **PR-AUC** | **0.8524** |
| FP pixels | 6,538,960 |
| FN pixels | 2,780,118 |
| Valid pixels | 54,984,704 |
| Foreground prevalence (valid) | 0.3549 |

### Macro (mean per patch) @ 0.50

| Metric | Value |
|--------|--------|
| Macro Dice | **0.6698** (σ ≈ 0.270) |
| Macro IoU | 0.5593 |
| Macro Precision | 0.7282 |
| Macro Recall | 0.7533 |

### Empty-mask / negative patches

| Group | n | Macro Dice @ 0.5 |
|-------|---|------------------|
| Zero foreground on valid mask | 31 | 0.0* |
| All oil-containing (fg > 0) | 808 | 0.696 |

\*Per-patch Dice is undefined or zero when GT has no foreground; macro mean is not a meaningful “segmentation quality” scalar for pure-negative patches. Micro metrics still count TN/FP correctly in the global pool.

**Artifacts:** `experiments/ml_v2/sos_vv_baseline_seed42/phase013_full_validation/phase013_summary.json`

---

## Task 3 — Threshold sweep (839 patches)

Thresholds: 0.20 – 0.80 (step 0.05). Curves: `phase013_full_validation/plots/threshold_curves_full_val.png`, CSV: `threshold_sweep.csv`.

| Threshold | Micro Dice | Micro Precision | Micro Recall |
|-----------|------------|-----------------|--------------|
| 0.35 | 0.7754 | 0.6818 | 0.8988 |
| 0.45 | 0.7806 | 0.7060 | 0.8730 |
| **0.50** | **0.7822** | **0.7190** | **0.8575** |
| **0.55** | **0.7827** | 0.7329 | 0.8398 |
| 0.65 | 0.7795 | 0.7626 | 0.7972 |
| 0.80 | 0.7476 | 0.8092 | 0.6947 |

- **Best micro Dice** on this grid: **0.55** (+0.0005 vs 0.50) — negligible; keep **0.50** as default per project rules.
- **Higher recall trade-off:** 0.35 → recall **0.899**, precision **0.682**.
- **Higher precision trade-off:** 0.70 → precision **0.778**, recall **0.770**.

---

## Task 4 — Stratified error analysis

Buckets by foreground prevalence on valid pixels:

| Bucket | n | Macro Dice | Macro Precision | Macro Recall |
|--------|---|------------|-----------------|--------------|
| Near-empty (fg < 5%) | 130 | 0.359 | 0.442 | 0.473 |
| Small slick (5–30%) | 321 | 0.612 | 0.683 | 0.739 |
| Large slick (≥ 30%) | 388 | 0.822 | 0.861 | 0.859 |

**Patterns**

- **False positives:** dominated by near-empty / low-FG patches (IDs overlap Phase 0.10: 705, 261, 81, …).
- **Missed oil:** high-FG patches with low recall (661, 217, 49, …).

**Galleries (4-column):** `phase013_full_validation/gallery/{worst_dice,false_positive,missed_oil,best_dice}/`

---

## Task 5 — API parity

- **120 calls** — 40 stratified val patches × thresholds **0.35, 0.50, 0.65**
- **Failures:** none
- **Max |Δp| (API vs direct):** **4.24×10⁻⁴**

Note: Full-val forward pass used **CUDA**; API parity calls used **`force_cpu=true`**, explaining sub-millimetre probability differences. Binary masks @ 0.5 remain aligned for operational checks. Phase 0.12 ten-patch parity was **0.0** on CPU-only path.

---

## Task 6 — Frontend QA

| Check | Result |
|-------|--------|
| `/detection` HTTP | **200** |
| Experimental panel wiring | File upload → `POST …/infer`; threshold → query param |
| Viz payload keys | `original_*`, `binary_mask_*`, `probability_heatmap_*`, `overlay_*` base64 PNGs |
| Invalid size / channels | **422** (Phase 0.12, unchanged) |

**Manual browser checklist** (recommended before demo): select EXPERIMENTAL model, upload `sentinel_0.png`, confirm heatmap/overlay, sweep threshold, confirm error on 128×128 upload.

Automated end-to-end browser testing was not run in CI for this phase.

---

## Task 7 — Recommendations & limitations

### Operating threshold

**Keep default 0.50** — matches training selection, Phase 0.10–0.12 contract, and is within **0.0005 Dice** of the sweep maximum.

### Known limitations

1. **Patch-level SOS val** — not scene-independent; lineage constraints apply.
2. **Phase 0.12 ten-patch** metrics must **not** be quoted as full-model performance.
3. **Macro Dice** on patches with empty GT is misleading; prefer **micro** for global quality.
4. Experimental API is **256×256 SOS uint8** only — not production Sigma0 scenes.

### Tooling

Recompute: `scripts/ml_v2_phase13_full_validation.py`  
(optional `--skip-api` for offline metrics only)

---

## Preservation statement

- No retraining, no checkpoint modification, no production model changes.
- Phase 0.12 report and artifacts **unchanged**.

---

_Phase 0.13 complete._
