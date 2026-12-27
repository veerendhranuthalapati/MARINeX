# REAL_S1 vs GulfOilSAR Preprocessing & dB Gate Report (`2026-12-27`)

Status: **STOPPED at Step 4** — GulfOilSAR VH dB percentiles clearly differ from `REAL_S1 TRAIN` both without thermal noise removal and with naive thermal noise removal. Per instructions, no 2048-block `S1_SOFT_GATE` inference, GeoJSON export, or label comparison was run, and no packages were installed.

No existing code, data, reports, models, TEST, or Part III files were modified or opened.

## 1. How `REAL_S1` TIFFs were made (from TIFF tags & local docs)

Inspected raw TIFFs under `$MARINEX_DATA_ROOT/raw/sentinel1/`:
- `8346860/images_oil/Oil/00000.tif`
- `8253899/images_lookalike/Lookalike/00000.tif`

Both carry a SNAP BEAM-DIMAP XML document in **TIFF tag `65000`** plus GeoTIFF tags `34264` (`ModelTransformationTag`), `34735` (`GeoKeyDirectoryTag`), and `34737` (`GeoAsciiParamsTag`):

| Property | Evidence from TIFF tags | Status |
|---|---|---|
| Product & workflow | `Dimap_Document name="..._Orb_NR_Cal_Spk_TC_dB.dim"` (`S1A_IW_GRDH_1SDV_...`) | **Known** (Apply Orbit File → Thermal Noise Removal → Radiometric Calibration → Speckle Filter → Terrain Correction → Linear to dB) |
| Bands & order | `BAND_INDEX 0` = `/Sigma0_VH_db.hdr`, `BAND_INDEX 1` = `/Sigma0_VV_db.hdr` (`float32`, `2048×2048×2`, LZW) | **Known** (`[VH, VV]` Sigma0 dB) |
| Orbit file | `Sentinel Precise S1A_OPER_AUX_POEORB_...` | **Known** |
| Calibration | `abs_calibration_flag: 1`, `Sigma0` (`calibration_factor: 99999.0` sentinel) | **Known** |
| Terrain correction | `is_terrain_corrected: 1`, CRS `EPSG:4326` (`WGS 84`), `range_spacing: 10.0` m, `azimuth_spacing: 10.0` m, `IMAGE_TO_MODEL_TRANSFORM` pixel size `8.983152841195215e-5` deg (~10 m) | **Known** |
| Multilook | `multilook_flag: 0` | **Known** (no extra multilook) |
| Speckle filter (`Spk`) | No `<Processing_Graph>` element in tag `65000` | **Unknown** (filter type, window size, looks not recorded) |
| Thermal noise removal (`NR`) floor / clamp | Not recorded in tag `65000` | **Unknown** (exact SNAP `min` floor / `re-introduce noise` setting not recorded) |
| DEM used in `TC` | Not recorded in tag `65000` | **Unknown** |
| dB conversion & cache clipping | `Sigma0_VH_db` / `Sigma0_VV_db`; `ml/data/real/dataset.py` clips cached `float16` arrays to `[-50, 10]` dB | **Known** |

*Note*: `configs/data/real_s1_v1.yaml` states `bands: [VV, VH]` and `georeferenced_expect: false`, which contradicts the raw TIFF tag `65000` (`[VH, VV]`, `EPSG:4326`). The raw TIFF tags are authoritative for the actual stored bytes (`ml/cascade/features.py` and `S1SoftGateDetector` both use `[VH, VV]`). The cached `.npz` files drop the GeoTIFF tags.

## 2. Selected non-G02 GulfOilSAR product

From `reports/cascade_precheck_2026-12-27/groups_split_freeze.json`:
- Excluded held-out `G02`: `S1A_IW_GRDH_1SDV_20220930T135205_20220930T135234_045235_05682E_94EF` (never opened).
- Selected development **`G01`** product (smallest zip, contains oil polygons):
  `S1A_IW_GRDH_1SDV_20220209T024737_20220209T024801_041830_04FABE_14FE`
  (`668.8 MB`, `2` oil polygons, `38` look-alike polygons per `reports/gulfoilsar_2026-12-26/shared_2022_products.csv`, raster shape `15828×25674`).

## 3. What `scripts/cascade_source_control_check.py` already does

Reusable / correct:
- `parse_annotation()` reads `geolocationGridPointList` for lon/lat ↔ pixel/line mapping.
- `parse_calibration()` reads `calibrationVectorList` `sigmaNought` LUT.
- `read_tiff()` reads `-vh-` and `-vv-` measurement TIFFs from the SAFE zip.
- `gpkg_wkb()` / `load_layer()` parse GulfOilSAR GeoPackage polygons read-only.

Omissions relative to `REAL_S1`:
- No thermal noise removal (`noise-*.xml` `noiseRangeLut × noiseAzimuthLut` is not subtracted).
- No speckle filter (`Spk`).
- No terrain correction (`TC`) or reprojection to `EPSG:4326` at `8.983e-5` deg.
- Invalid DN (`<= 0`) is filled with `0.0 dB` before `clip(-50, 10)` (matches joint-zero fill convention only loosely; `0 dB` is bright radar backscatter rather than no-data).

## 4. dB percentile comparison vs `REAL_S1 TRAIN` (**STOP TRIGGER**)

`REAL_S1 TRAIN` summary computed from `reports/oof_2026-12-27/db_compare_products.partial.csv` (`n=1,798` products). GulfOilSAR `14FE` measured on a 4×4 stride sample (`3957×6419`) both **without** NR and **with** exact ESA `noiseRangeLut × noiseAzimuthLut` NR (handling ragged `noiseRangeVector` pixel lengths):

| Source | VH p05 / p50 / p95 (dB) | VV p05 / p50 / p95 (dB) | Notes |
|---|---:|---:|---|
| **`REAL_S1 TRAIN` (`n=1,798`, median of product pcts)** | `-38.70 / -32.88 / -28.38` | `-23.47 / -20.22 / -17.16` | Product `p50` 5–95% range: VH `-37.28..-19.00`, VV `-27.78..-11.95` |
| `REAL_S1 TRAIN` oil (`n=851`) | `-39.59 / -33.59 / -28.81` | `-22.97 / -20.06 / -17.56` | |
| `REAL_S1 TRAIN` look-alike (`n=478`) | `-38.22 / -32.75 / -27.84` | `-28.02 / -22.76 / -18.27` | |
| `REAL_S1 TRAIN` no-oil (`n=469`) | `-37.06 / -31.61 / -27.22` | `-21.25 / -18.23 / -14.66` | |
| **G01 `14FE` — Cal only (no NR)** | `-30.55 / -25.58 / -21.25` | `-24.75 / -19.89 / -14.07` | **VH `p50` is `+7.30 dB` higher** |
| **G01 `14FE` — Cal + NR (clamp `1e-5`)** | `-50.00 / -38.24 / -24.02` | `-29.26 / -21.05 / -14.46` | **`45.02%` of VH pixels `<= 0` before clamp**; `p50` `-5.36 dB` lower |
| **G01 `14FE` — Cal + NR (`> 0` only)** | `-40.75 / -29.86 / -22.55` | `-28.34 / -20.99 / -14.43` | Spread `18.2 dB` vs `10.3 dB` (`REAL_S1` is speckle-filtered) |

The other 7 already-computed G01 products in `reports/oof_2026-12-27/db_compare_products.partial.csv` (cal only, no NR) show the exact same offset: VH `p50` ranges from `-26.24` to `-24.33 dB` (`+6.6` to `+8.6 dB` above `REAL_S1 TRAIN`).

### Why this stops the run
- **Without NR**, GulfOilSAR VH sits `+7.3 dB` above `REAL_S1 TRAIN` because the Sentinel-1 IW thermal noise floor (~`-25 dB` in cross-pol) is still present.
- **With naive NR**, `45.02%` of unfiltered VH pixels go negative before clamping (speckle variance around the noise floor), pinning `p05`/`p25` at `-50 dB` and shifting `p50` to `-38.24 dB`.
- Because `REAL_S1` is speckle-filtered (`Spk`), its VH `p95 - p05` spread is `~10.3 dB` vs `18.2 dB` in unfiltered GulfOilSAR (`> 0` only).
- Running `S1_SOFT_GATE` (especially the classifier, which takes raw clipped `[-50, 10] → [0, 1]` without scene-median shift) directly on this unmatched VH distribution would test a domain/preprocessing shift, not a valid end-to-end check of the detector.

## 5. Options to proceed (waiting for your choice)

1. **Best fidelity (recommended)**: Run ESA SNAP (`gpt`) `Apply-Orbit-File → ThermalNoiseRemoval → Calibration(Sigma0) → Speckle-Filter(e.g. Lee Sigma / Refined Lee) → Terrain-Correction(10 m, EPSG:4326) → LinearToFromdB` on `14FE`, verify its VH/VV percentiles match `REAL_S1 TRAIN`, then run 2048-block `S1_SOFT_GATE` and export GeoJSON.
2. **Python-only approximation**: Apply `rasterio` + `NR` **before** a box/Lee speckle filter in linear power (reduces the negative-after-NR rate), re-check VH/VV percentiles against `REAL_S1 TRAIN`, and only run the 2048-block cascade + GeoJSON if the gap closes.
3. **Diagnostic-only run as-is**: Proceed with `14FE` using cal-only (or NR + clamp) and explicitly label the GeoJSON/report as an out-of-distribution preprocessing mismatch check.
