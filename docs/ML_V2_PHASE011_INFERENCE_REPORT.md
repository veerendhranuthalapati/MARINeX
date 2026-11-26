# ML V2 Phase 0.11 — Model freeze & experimental inference integration

**Status:** EXPERIMENTAL (not production)  
**Release:** `SOS_VV_BASELINE_SEED42_EPOCH3` / `marinex-sos-vv-experimental-v0.11`  
**Date:** 2026-11-09  

Prior phases: [Phase 0.9 training](./ML_V2_PHASE09_TRAINING_REPORT.md), [Phase 0.10 evaluation](./ML_V2_PHASE010_EVALUATION_REPORT.md)

---

## 1. Frozen model artifacts

| Item | Value |
|------|--------|
| **Checkpoint (canonical, unmodified)** | `experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt` |
| **SHA256** | `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468` |
| **Selected epoch** | 3 (best `val_loss` 0.5744) |
| **Architecture** | U-Net, `in_channels=1`, `base_features=32` |
| **Parameter count** | **7,762,465** |
| **Training seed** | 42 |
| **Mask policy** | **0.8.0** |
| **Default inference threshold** | **0.50** |

**Immutable release manifest (generated, does not copy weights):**

- `artifacts/ml_v2/sos_vv_baseline_seed42_release_manifest.json`
- `experiments/ml_v2/sos_vv_baseline_seed42/model_release_manifest.json`

Regenerate (read-only on checkpoints): `scripts/ml_v2_phase11_freeze_sos_vv.py`

**Preserved unchanged:** `checkpoint_best.pt`, `checkpoint_last.pt`, smoke checkpoint, `training_manifest.json`, `training_result.json`.

**Dataset provenance (from manifest):** SOS DeepSAR patches under `MARINEX_DATA_ROOT/raw/deep_sar_sos/extracted`; **3354** train / **839** val Sentinel VV patches.

---

## 2. Preprocessing contract

| Field | Contract |
|-------|----------|
| Input dtype | `uint8` |
| Spatial size | **256 × 256** (strict) |
| Channels | 1 (grayscale) or 3 (RGB with identical bands → collapsed VV) |
| Normalisation | **divide_by_255** → float32 ∈ [0, 1] |
| Sigma0 dB / REAL_S1 adapter | **Not used** |
| Second polarisation | **Not fabricated** |

Implementation: `ml/inference/sos_vv.py` (reuses `ml/data/sos/sentinel_vv.preprocess_image_array`).

---

## 3. Inference adapter

| Module | Role |
|--------|------|
| `ml/inference/sos_vv.py` | Load checkpoint, preprocess, forward, threshold, overlay helpers |
| `backend/app/services/inference/sos_vv_experimental.py` | Cached model, PNG upload, base64 visualisations |

**Outputs per patch:**

- `probability_map` (256×256 float32)
- `binary_mask` (uint8, thresholded)
- `input_image_uint8` (preserved display channel)
- Metadata + timing
- Optional visualisation PNGs (original, mask, heatmap, overlay)

**Validation:** finite outputs enforced; invalid size/channel raises explicit errors.

---

## 4. API endpoints (isolated)

Mounted under `/api/v1` — **does not** replace `/detection/run/*` production path.

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/ml/sos-vv/experimental/info` | Model id, SHA256, input requirements, val metrics (informational) |
| `POST` | `/ml/sos-vv/experimental/infer` | Multipart PNG upload; query `threshold` (default 0.50), `include_visualization`, `force_cpu` |

All responses include `experimental: true` and an operational disclaimer.

**Configuration:** `backend/app/core/config.py` — `SOS_VV_CHECKPOINT_PATH`, `SOS_VV_VERIFY_CHECKSUM`, `SOS_VV_DEFAULT_THRESHOLD`.

---

## 5. Frontend integration

**Page:** SAR Detection (`frontend/src/pages/DetectionPage.tsx`)

- Model selector includes **SOS VV-only U-Net (experimental)** with `EXPERIMENTAL` badge.
- When selected, **production scene segmentation is disabled**; users run inference via `SosVvExperimentalPanel`:
  - 256×256 PNG upload
  - Adjustable threshold slider
  - Original / mask / probability heatmap / overlay
  - Model metadata (id, checkpoint hash prefix)

**API client:** `MarineXApi.getSosVvExperimentalInfo`, `runSosVvExperimentalInfer` in `frontend/src/services/api.ts`.

Production models (`unet`, `segformer`, …) still map to `PRODUCTION_ML` unchanged.

---

## 6. Test results

| Suite | Result |
|-------|--------|
| `ml/tests/test_sos_vv_inference.py` | **5 passed** (checkpoint load, shape, deterministic CPU, invalid size, finite outputs; optional CUDA) |
| `backend/tests/test_sos_vv_inference.py` | **4 passed** (info, infer, 422 on bad size, production `/ml/card` unchanged) |
| `frontend` `npm run build` | **PASS** |

Covered: checkpoint loading, preprocessing consistency, output dimensions, threshold monotonicity, deterministic CPU inference, invalid input handling, production API unchanged.

---

## 7. Performance measurements

Measured on developer host (single 256×256 patch, CPU, 20 repeats):

| Metric | Value |
|--------|--------|
| Mean latency | ~**123 ms** |
| Median latency | ~**118 ms** |

GPU inference is supported when CUDA is available (`force_cpu=false`); thermal policy was **not** modified in this phase.

---

## 8. Production limitations

- **EXPERIMENTAL** — patch-level SOS VV validation metrics only (Dice 0.7822 @ 0.5 on held-out SOS val patches).
- **Not** calibrated for Sentinel-1 Sigma0 production scenes or dual-pol `PRODUCTION_ML` pipeline.
- **Not** a replacement for `marinex-unet-v1.0.0` / `/detection/run/{scene_id}`.
- No geographic or scene-level generalisation claims.
- Full-scene tiling for SOS swaths is **out of scope** for v0.11 (single 256×256 patch only).

---

## 9. Thermal findings (reconciled event log)

From `thermal_events.jsonl` (2,320 events), cross-check in release manifest:

| Finding | Value |
|---------|--------|
| Peak GPU temperature | **94°C** |
| **90°C reached** | **Yes** |
| Emergency stops | **6** (5× temp **90–91°C** @ **90°C** policy; 1× `max_pause_s` 900s timeout) |
| Pause starts / resumes | **814** / **805** |
| Cumulative pause interval (pause_start → resume, timestamped) | **~35,608 s (~9.89 h)** |
| Final training segment (watcher) | 684 pauses, 4,439 s paused |

**Reconciliation note:** Cumulative pause time from event pairs spans the full multi-segment overnight log (all training attempts). The final child run’s `watcher_stats.paused_s` (~4.4 h) is a subset of that total — both figures are consistent when scoped to **full log** vs **last segment**.

**Root causes:** inter-batch thermal sampling, laptop GPU thermals, duplicate trainer processes during recovery (Phase 0.9). Thermal limits in `configs/gpu_safety.yaml` were **not** changed in Phase 0.11.

---

## 10. Next steps (no training in 0.11)

- Optional: SOS patch gallery picker wired to `MARINEX_DATA_ROOT` (browser still upload-only).
- Optional: epoch snapshot policy before future training runs.
- REAL_S1 / dual-pol track remains separate from this experimental endpoint.

---

_Artifacts: `scripts/ml_v2_phase10_sos_audit.py`, `scripts/ml_v2_phase11_freeze_sos_vv.py` — Phase 0.11 complete._
