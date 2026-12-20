# MARINeX ML V2 — data acquisition & validation pilot report

**Phase:** data acquisition and validation only — **no training started.**

Generated: 2026-11-08 (pilot automation on dev host).

## 1. Phase 0 — protected baseline status

| Item | Status |
|---|---|
| Active GPU training | None (`nvidia-smi` compute apps empty) |
| Flagged `real_s1_train` processes | None |
| REAL_S1_V1 manifest | **3020** rows (oil 1350 / no_oil 835 / lookalike 835) |
| Downloaded pairs on this host | **36** pilot (full Zenodo archives in `marinex_data/raw/sentinel1/{8346860,8253899,13761290}`) |
| Frozen synthetic U-Net | `models/best_model/marinex_unet_v1.pt` present |
| A2 training | **Not started** (see `docs/REAL_S1_A2_PRELAUNCH.md`); no interference |
| GlobalOSD-SAR local root | `GLOBALOSD_SAR_ROOT` **not set** — archive not on disk |
| Deep-SAR SOS local root | `DEEP_SAR_SOS_ROOT` **not set** — archive not on disk |

Artifacts: `artifacts/ml_v2/PHASE0_STATUS.md`, staging copy under `staging/real_s1_v2/reports/`.

## 2. ASF Sentinel-1 pilot catalogue

- **Regions probed:** 8 (Gulf of Mexico, North Sea, Arabian Sea, Mediterranean, Brazil offshore, West Africa, South China Sea, Huntington Beach).
- **Catalogue hits (GRD_HD IW):** **32**
- **Selected diverse staging list:** **18** granules (metadata JSON + registry CSV).
- **Verified segmentation masks:** **0** (catalogue-only; unlabeled by policy).

Storage (isolated from REAL_S1_V1):

- `MARINEX_DATA_ROOT/staging/real_s1_v2/asf/catalog/pilot_catalog_*.json`
- `MARINEX_DATA_ROOT/staging/real_s1_v2/registry/asf_pilot_samples.csv`

### Download attempt (pilot)

| Outcome | Count | Notes |
|---|---|---|
| Complete | 0 | |
| Failed | 1 | First granule ~413 MB — auth/network error in dev attempt |
| Skipped (size cap) | 1 | 693 MB > 600 MB pilot cap |

Re-run with higher `--max-mb` or subset-specific cap after disk check. Do not import into training without labels.

**Script:** `scripts/ml_v2_asf_pilot_acquire.py`

## 3. HyP3 compatibility

- **Production verdict:** `NOT_VERIFIED_FOR_PRODUCTION_ML` (unchanged).
- **API status:** Earthdata auth configured; HyP3 SDK version mismatch on `find_jobs(limit=)` — **patched** with fallback (restart API to pick up).
- **RTC vs U-Net contract:** polarisation order, sigma0 vs gamma0, dB vs linear, resolution, and normalisation remain **UNVERIFIED** until a local RTC GeoTIFF is inspected (`scripts/ml_v2_hyp3_compatibility_report.py --geotiff <path>`).
- **No HyP3 jobs submitted** in this pilot (compatibility gate first).

## 4. Labels & annotation

- Annotation workflow: `docs/ML_V2_ANNOTATION_WORKFLOW.md`
- Label harmonisation: `docs/ML_V2_LABEL_HARMONISATION.md`
- **Pseudo-GT:** forbidden.
- **Verified masks on new ASF scenes:** **0**

## 5. OSCAR environmental pilot

- Request: point (33.7°N, 118.2°W), 2024-06-01T12:00:00Z, OSCAR L4 NRT V2.0 (`10.5067/OSCAR-25N20`).
- **Harmony client:** updated for current `harmony-py` API (`job_id`-based wait/status/download).
- **Latest attempt:** FAILED — Harmony response `75 percent maximum errors exceeded` (provider-side; retry with different date/bbox or via PO.DAAC direct access).
- **Drift model:** OSCAR u/v intended as environmental overlay for Lagrangian drift only — **not** U-Net input.

Re-run: `scripts/ml_v2_oscar_pilot.py` when Harmony/URS access is healthy.

## 6. Proposed REAL_S1_V2 structure

Spec: `configs/data/real_s1_v2_staging.yaml`

| Path | Purpose |
|---|---|
| `staging/real_s1_v2/asf/` | Unlabeled ASF acquisitions |
| `staging/real_s1_v2/hyp3/` | RTC jobs + compatibility reports |
| `staging/real_s1_v2/oscar/` | Harmony subsets |
| `staging/real_s1_v2/registry/` | Sample-level registry CSV |
| `staging/real_s1_v2/labels/` | Human-verified masks + provenance |

**Publish gates:** images validated, labels validated, preprocessing documented, duplicates resolved, leakage audit pass, independent val reserved.

## 7. Three-dataset audit summary

| Dataset | On-disk audit |
|---|---|
| REAL_S1_V1 | Manifest OK; full 3020-scene spec; 36 local pilot pairs |
| GlobalOSD-SAR (Zenodo 15286918) | **NOT LOCATED** — set `GLOBALOSD_SAR_ROOT` and re-run `scripts/ml_v2_multi_dataset_audit.py` |
| Refined Deep-SAR SOS (15298010) | **NOT LOCATED** — set `DEEP_SAR_SOS_ROOT` |

## 8. Recommended next steps (no training)

1. Download GlobalOSD-SAR and SOS archives to dedicated roots; re-run multi-dataset audit + duplicate/leakage scans.
2. Complete HyP3 URS app approval if still required; submit **1–2** RTC jobs on pilot granules; inspect GeoTIFF statistics.
3. Re-run OSCAR pilot after API restart; validate u/v units and missing values.
4. Optionally download 3–5 smaller ASF granules under a raised size cap into staging.
5. Stand up annotation queue for chosen spill-adjacent granules (human labels only).
6. When prerequisites pass, design experiments A–E per your phase 7 spec — **still no locked-test tuning**.

## 9. Training experiment design (deferred)

- **Model A:** existing dual-pol REAL_S1_V1 baseline (reuse frozen checkpoint).
- **Model B–E:** VV-only, expanded VV, hard-negative, optional auxiliary head — **blocked** until dataset audits and adapters exist.

Thermal policy (`configs/gpu_safety.yaml`): unchanged; do not run competing GPU jobs.
