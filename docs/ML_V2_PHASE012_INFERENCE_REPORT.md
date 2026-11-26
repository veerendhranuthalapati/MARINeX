# ML V2 Phase 0.12 — Live inference validation

**Date:** 2026-11-09  
**Model:** `experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt`  
**Scope:** Patch-level SOS **validation** patches only — **not** a new benchmark  

Prior: [Phase 0.11 inference integration](./ML_V2_PHASE011_INFERENCE_REPORT.md)

---

## 1. Application verification (Task 1)

| Check | Result |
|-------|--------|
| Backend | `uvicorn` on **127.0.0.1:8000** — `/api/v1/health` **200** |
| Frontend | **http://127.0.0.1:5173/detection** — **200** |
| Experimental API info | `GET /api/v1/ml/sos-vv/experimental/info` — OK |
| Checkpoint SHA (API) | `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468` |
| Checkpoint SHA (disk) | **Match** |
| Model id | `marinex-sos-vv-experimental-v0.11` |
| Production `/ml/card` | Unchanged — `marinex-unet-v1.0.0` |
| Experimental UI | Detection → **SOS VV-only U-Net (EXPERIMENTAL)** panel active |

No checkpoint or production detection changes.

---

## 2. Validation image selection (Task 2)

**Source:** `experiments/ml_v2/sos_vv_baseline_seed42/training_manifest.json` **val** partition only (839 patches).  
**Mask policy:** 0.8.0 (ambiguous pixels excluded from metrics when present).

| Sample ID | Category | FG prevalence (valid) | Image | Mask |
|-----------|----------|------------------------|-------|------|
| 0 | correct_oil_large | 0.797 | `…/val/sentinel_0.png` | `…/val/sentinel_0.png` |
| 101 | correct_oil | 1.000 | `sentinel_101.png` | `sentinel_101.png` |
| 10 | correct_oil_small | 1.000 | `sentinel_10.png` | `sentinel_10.png` |
| 661 | missed_oil | 0.861 | `sentinel_661.png` | `sentinel_661.png` |
| 217 | missed_oil | 0.700 | `sentinel_217.png` | `sentinel_217.png` |
| 705 | false_positive | 0.033 | `sentinel_705.png` | `sentinel_705.png` |
| 261 | false_positive | 0.045 | `sentinel_261.png` | `sentinel_261.png` |
| 620 | difficult_boundary | 0.020 | `sentinel_620.png` | `sentinel_620.png` |
| 198 | difficult_boundary | 0.053 | `sentinel_198.png` | `sentinel_198.png` |
| 107 | empty_or_negative | 0.018 | `sentinel_107.png` | `sentinel_107.png` |

Paths under `MARINEX_DATA_ROOT/raw/deep_sar_sos/extracted/`.  
**Note:** This set is **purposefully diverse** (from Phase 0.10 error analysis), not a random val draw. SOS patch lineage has known scene-level limitations — do **not** treat aggregate numbers as scene-independent evaluation.

---

## 3. API inference (Task 3)

**Primary path:** `POST /api/v1/ml/sos-vv/experimental/infer` with PNG upload, `threshold=0.50`, `include_probability_map=true`, `force_cpu=true`.

For each sample:

- Original PNG read from val partition
- Uploaded through HTTP (no direct `predict` for primary metrics)
- Probability map retrieved via API payload (`probability_map.data_base64`)
- Binary mask derived from probability @ threshold
- API visualizations saved under `api_visualizations/<id>/`

**Runner:** `scripts/ml_v2_phase12_live_validation.py`

---

## 4. Visual gallery (Task 4)

Four-column panels (SAR, GT on valid mask, prediction, overlay):

`experiments/ml_v2/sos_vv_baseline_seed42/phase012_inference_validation/gallery/`

| File | Highlight |
|------|-----------|
| `0_correct_oil_large.png` | Strong agreement |
| `661_missed_oil.png` | Large FN region |
| `705_false_positive.png` | FP on low-FG patch |
| `620_difficult_boundary.png` | Boundary disagreement |
| `107_empty_or_negative.png` | Near-empty GT |

---

## 5. Metrics (Task 5) @ threshold 0.50

**Per-image (API probability map, masked metrics):**

| ID | Dice | IoU | Precision | Recall | FP px | FN px |
|----|------|-----|-----------|--------|-------|-------|
| 0 | 0.979 | 0.959 | 0.980 | 0.977 | 1,019 | 1,188 |
| 101 | 0.999 | 0.998 | 1.000 | 0.998 | 0 | 158 |
| 10 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 661 | 0.138 | 0.074 | 1.000 | 0.074 | 0 | 52,262 |
| 217 | 0.080 | 0.042 | 1.000 | 0.042 | 0 | 43,948 |
| 705 | 0.065 | 0.033 | 0.033 | 1.000 | 63,339 | 0 |
| 261 | 0.087 | 0.045 | 0.045 | 1.000 | 62,556 | 0 |
| 620 | 0.550 | 0.380 | 0.435 | 0.749 | 1,296 | 335 |
| 198 | 0.553 | 0.382 | 0.932 | 0.393 | 100 | 2,102 |
| 107 | 0.564 | 0.393 | 0.502 | 0.644 | 767 | 428 |

**Aggregate over these 10 patches (655,360 valid pixels):**

| Dice | IoU | Precision | Recall | FPR | FNR |
|------|-----|-----------|--------|-----|-----|
| 0.631 | 0.461 | 0.603 | 0.662 | 0.360 | 0.338 |

**Not a benchmark** — includes hard negatives and failure modes by design.

### API vs direct inference

| Metric | Value |
|--------|--------|
| Max \|Δp\| across 10 samples | **0.0** |
| Tolerance | 1e-5 |
| Within tolerance | **Yes** |

Direct CPU `predict_sos_vv_patch` used **only** for parity check, not primary metrics.

---

## 6. Threshold comparison (Task 6)

Aggregated over the same 10 patches (API, full val patch set not re-run):

| Threshold | Precision | Recall | Dice | IoU |
|-----------|-----------|--------|------|-----|
| 0.35 | 0.608 | 0.695 | 0.648 | 0.480 |
| 0.45 | 0.605 | 0.672 | 0.637 | 0.467 |
| **0.50** | **0.603** | **0.661** | **0.631** | **0.461** |
| 0.55 | 0.602 | 0.653 | 0.626 | 0.456 |
| 0.65 | 0.599 | 0.638 | 0.618 | 0.448 |

**Default remains 0.50.** On this hard 10-patch slice, lowering threshold **increases recall** slightly (+3.4 pp 0.50→0.35) with small precision trade-off.

CSV: `phase012_inference_validation/threshold_comparison.csv`

---

## 7. Performance & frontend QA (Task 7)

| Metric | Value |
|--------|--------|
| First `/info` round-trip (model warm) | ~3 ms |
| API `processing_duration_ms` (median) | **~103 ms** |
| API `processing_duration_ms` (mean) | **~118 ms** |
| HTTP wall time (median, incl. viz + b64) | **~204 ms** |
| Device for validation run | **CPU** (`force_cpu=true`) |

GPU path not exercised in this validation batch (thermal limits unchanged).

**API negative tests:**

| Case | HTTP | Detail |
|------|------|--------|
| 64×64 PNG | **422** | `expected 256x256, got 64x64` |
| Mismatched RGB channels | **422** | channel collapse rejected |

**Frontend (manual + routing):**

- `/detection` serves experimental selector and `SosVvExperimentalPanel`
- Upload / threshold / overlay / heatmap use same API contract validated above
- Production scene run disabled when experimental model selected

---

## 8. Artifacts & recommendations

| Artifact | Path |
|----------|------|
| Summary JSON | `experiments/ml_v2/sos_vv_baseline_seed42/phase012_inference_validation/phase012_summary.json` |
| Gallery | `…/phase012_inference_validation/gallery/` |
| API viz dumps | `…/api_visualizations/` |
| Validator script | `scripts/ml_v2_phase12_live_validation.py` |

### Recommendations

1. **Keep default threshold 0.50** for product consistency with Phase 0.9/0.10.
2. **Label UI outputs EXPERIMENTAL** when showing SOS patch results (already in place).
3. Optional: expose `include_probability_map` in UI for analyst export (API added for validation tooling).
4. Re-run live validation after backend deploy via `scripts/ml_v2_phase12_live_validation.py`.
5. Do **not** promote 10-patch aggregate metrics to operational accuracy claims.

---

## API change (validation support)

Experimental infer accepts `include_probability_map=true` → returns float32 `probability_map` (base64). Default **false** for normal UI calls.

---

_Phase 0.12 complete — no retraining, production detection unchanged._
