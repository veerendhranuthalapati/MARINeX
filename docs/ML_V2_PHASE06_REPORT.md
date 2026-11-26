# ML V2 Phase 0.6 — SOS scientific audit

**Training:** disabled

| Decision | Verdict |
|---|---|
| Start GPU / `real_s1_train` | **NO-GO** |
| SOS Sentinel VV-only adapter work | **CONDITIONAL GO** (after frozen mask binarization policy) |
| Merge SOS into REAL_S1 U-Net pipeline | **NO-GO** |

Artifacts: `artifacts/ml_v2/PHASE06_SOS_SCIENTIFIC_AUDIT.json` · Galleries: `raw/deep_sar_sos/reports/phase06_gallery/{sentinel,palsar}/` (12 panels)

## 1. Sentinel-1 SOS technical (n=4193)

- Format: PNG ['uint8'], dims `{'256x256': 4193}`
- Channels: [3] (RGB identical fraction sampled: 1.0)
- Radiometry: uint8 PNG thumbnails; 3 channels observed — NOT raw Sigma0 dB SAR. Treat as visualization/augmented patches per SOS paper (Zhu et al.).
- Polarisation (documented): VV (Sentinel-1)
- Dim mismatches: 0, corrupt: 0
- Foreground prevalence (mean frac): {'mean_fraction_pixels_gte_200_or_1': 0.30658066338125856, 'median': 0.2230224609375, 'p95': 0.90135498046875}
- Gallery: `C:\Users\veere\marinex_data\raw\deep_sar_sos\reports\phase06_gallery\sentinel`

## 2. Label quality

- Mask values (top): `[(0, 4141), (255, 4001), (9, 813), (60, 812), (195, 806), (144, 796), (246, 793), (111, 792)]`
- Policy: no silent negative fill for ambiguous edge pixels

## 3. PALSAR (n=3877)

- Separate dataset; HH (ALOS PALSAR)
- Same PNG encoding pattern; gallery `C:\Users\veere\marinex_data\raw\deep_sar_sos\reports\phase06_gallery\palsar`

## 4. REAL_S1 extraction plan

- Physical pairs now: **36**
- Policy: Extract to parallel tree `raw/sentinel1_full/` or per-record `extracted_<record_id>/` — never overwrite pilot paths under `images_oil/`, `images_lookalike/`, etc. Part III 13761290 LOCKED_TEST: extrac...

## 5. Leakage

- Train∩Val numeric IDs (sentinel): **839** (different file content)
- Scene-level risk: **7** S1 source scenes → use scene-grouped eval for generalisation claims

## 6. Configs (not trained)

- `C:\Users\veere\Desktop\MARINeX\configs\training\real_s1_v1_dualpol_unet_frozen_contract.yaml`
- `C:\Users\veere\Desktop\MARINeX\configs\training\sos_sentinel_vv_only_unet_NOT_TRAINED.yaml`

## 7. ASF / NASA

- Deferred: {'asf_grd_downloads': '0/3 complete — datapool zip path issue', 'hyp3': 'NOT_VERIFIED_FOR_PRODUCTION_ML', 'oscar_harmony': '75% errors exceeded — PO.DAAC fallback', 'deferred': True}

## 8. Blockers

- Input is uint8 PNG, not Sigma0 dB — independent adapter required
- Scene-level leakage: only ~7 source S1 scenes — official val is patch-held-out
- Multi-value masks — binarization policy must be frozen before training