# ML V2 — Phase 0.5 materialisation & validation report

**Training status:** disabled (no `real_s1_train`, no GPU jobs).

**Artifacts:** `artifacts/ml_v2/PHASE05_MATERIALISE.json`, `staging/real_s1_v2/reports/*`.

---

## 1. REAL_S1_V1 reconciliation

| Metric | Value |
|---|---|
| Manifest rows | **3,020** (full Zenodo catalogue in CSV; manifest **not** modified) |
| `downloaded=true` | **36** (pilot `fetch_real_s1.py --k 12` per class) |
| Physical image+mask on disk | **36** / **36** readable |
| Pair validation | **36** valid, **0** invalid (`validate_real_s1_pairs.py`) |
| Duplicate image SHA256 among pilot | **0** groups |

**Why 3,020 vs 36:** The CSV enumerates the **full** REAL_S1_V1 corpus (1,200 + 685 + 685 + 450 locked-test slots in metadata). This host holds a **deterministic pilot extract** only:

| Zenodo part | Role | Archives on disk | TIFF pairs extracted |
|---|---|---|---|
| 8346860 | oil | 1× `.7z` (small stub/partial on dev host) | 24 image-side files under tree |
| 8253899 | no_oil + lookalike | 2× `.7z` stubs | 48 TIFFs in tree (= 36 paired + mask TIFFs counted in tree walk) |
| 13761290 | **LOCKED_TEST** | directory present, **no** local tiles | **0** — correct for locked set on pilot host |

**2984** manifest rows are metadata-only until full 7z extraction (typically Colab / dedicated disk).

---

## 2. Refined Deep-SAR SOS (Zenodo [15298010](https://zenodo.org/records/15298010))

### Downloads identified (`C:\Users\veere\Downloads`)

| File | MD5 | Result |
|---|---|---|
| `images.zip` | `e5272875611e8b5a2a0d49972224c842` | **MATCH** (~1.07 GB) |
| `masks.zip` | `09c8a279603c8d7b73c6dc64f91e1106` | **MATCH** (~27 MB) |
| `Unconfirmed 708695.crdownload` | — | **Absent** on disk now; complete `images.zip` supersedes it (do **not** rename `.crdownload`) |

### Staging layout

- **Root:** `C:\Users\veere\marinex_data\raw\deep_sar_sos`
- Archives copied (not moved): `archives/images.zip`, `archives/masks.zip`
- Extracted: `extracted/images/`, `extracted/masks/` (skipped on re-run if marker present)
- **Env:** `DEEP_SAR_SOS_ROOT=C:\Users\veere\marinex_data\raw\deep_sar_sos`

### Inventory

| Item | Count |
|---|---|
| Image–mask pairs matched `(sensor, split, id)` | **8,070** |
| Missing masks / images | **0** |
| Train / val (images) | **6,455 / 1,615** |
| Sentinel-1 PNGs | **4,193** |
| PALSAR PNGs | **3,877** |
| Raw mask PNG files in tree | **16,140** (includes **8,070** `__MACOSX`/`._` duplicates) |

**Mask count “16k vs 8k” explanation:** Published **8,070** image samples each have one mask in `train/` or `val/`. The zip also unpacks macOS sidecar PNGs (`__MACOSX/.../._*.png`), doubling the raw PNG count. Pairing uses real paths only.

**Mask semantics (sampled):** multi-class indices (0, 255, 1–18…) — **not** binary REAL_S1_V1 oil masks; harmonisation required before any joint training.

**SOS readiness:** **READY_FOR_AUDIT** (materialised; no training).

---

## 3. GlobalOSD-SAR (Zenodo [15286918](https://doi.org/10.5281/zenodo.15286918))

### Materialised

- **Root:** `C:\Users\veere\marinex_data\raw\globalosd_sar\catalogue\`
- Shapefile sets copied from Downloads (`positives.*`, `negatives.*`)
- **Env:** `GLOBALOSD_SAR_ROOT=C:\Users\veere\marinex_data\raw\globalosd_sar`

### Catalogue stats

| Layer | Features | CRS | Fields (sample) |
|---|---|---|---|
| Positives | **100,329** | WGS84 geographic | `Date`, `Category`, `Subcategor`, `CenterX`, `CenterY` |
| Negatives | **100,134** | WGS84 geographic | `Date`, `Category`, `CenterX`, `CenterY` |

Example positive: `20141020`, `Ships`, lon/lat ~1.63°E, 36.84°N.

**Raster SAR patches:** **NOT** on disk — vectors only. Do **not** treat GlobalOSD as image-segmentation-ready until rasters are acquired.

**GlobalOSD readiness:** **CATALOGUE_ONLY** — **NOT READY** for pixel-level training.

---

## 4. Multi-dataset audit

Script: `scripts/ml_v2_multi_dataset_audit.py` (roots default to `marinex_data/raw/*`).

- REAL_S1_V1: manifest-level audit unchanged.
- SOS: **8070** indexed PNG pairs under `extracted/`.
- GlobalOSD: **0** training rasters; shapefiles present.
- Cross-dataset leakage / duplicate scan: **PENDING** (full SOS+GlobalOSD+REAL_S1 sha crosswalk not run).

---

## 5. ASF pilot downloads (3 granules)

**Disk free:** ~**15.35 GB** on `C:` (tight for multi-GB GRD zips).

| Granule | Size | Outcome | Class |
|---|---|---|---|
| 3 smallest from pilot catalog | 413–705 MB | **FAILED** | `http_or_storage` |

**Diagnosis:** Earthdata auth **OK**, granule search **OK**, but `granule.download()` returned **no `.zip` path** (metadata `.iso.xml` skip / empty result). Not a local size-cap rejection in this run.

**Staging:** `staging/real_s1_v2/asf/granules/` — **no complete GRD products** yet.

**Next:** use ASF Vertex / `asf_search` download with explicit product URL, or queue via existing API `run_download` after index fix; verify URS app permissions for datapool.

---

## 6. HyP3 readiness (no jobs submitted)

- Auth: **configured**
- SDK status probe: **OK** (0 recent jobs)
- Verdict: **`NOT_VERIFIED_FOR_PRODUCTION_ML`**
- **No RTC jobs** submitted (per approval rule)

Test plan (when approved): one pilot granule → RTC → inspect GeoTIFF stats vs REAL_S1 σ⁰ dB contract (`scripts/ml_v2_hyp3_compatibility_report.py --geotiff …`).

---

## 7. OSCAR / Harmony diagnostic

| Parameter | Value |
|---|---|
| Collection | `C2102958977-POCLOUD` (OSCAR L4 NRT V2.0) |
| Conservative bbox | 33.4–33.9°N, 118.0–118.6°W |
| Time | 2024-08-15 |
| Variables | `u`, `v` |

**Result:** **FAILED** again — `75 percent maximum errors exceeded` (Harmony service-side).

**Fallback (documented, not executed):** [PO.DAAC OSCAR dataset page](https://podaac.jpl.nasa.gov/dataset/OSCAR_L4_OC_NRT_V2.0) — Drive/OPeNDAP. **No fabricated currents.**

Drift model: **not modified.**

---

## 8. Registry

`staging/real_s1_v2/registry/dataset_sources_phase05.csv` — REAL_S1_V1, SOS, GlobalOSD source records with materialisation status.

---

## 9. GO / NO-GO — next dataset-prep phase

| Component | Decision |
|---|---|
| REAL_S1_V1 pilot integrity | **GO** (36/36 pairs) |
| SOS materialisation | **GO** (MD5 PASS, 8070 pairs) |
| GlobalOSD rasters | **NO-GO** (catalogue only) |
| ASF GRD staging | **NO-GO** (0/3 downloads) |
| HyP3 RTC validation | **NO-GO** (await job + radiometry report) |
| OSCAR currents | **NO-GO** (Harmony failing) |

**Overall: NO-GO for combined multi-dataset training pipeline.**

**GO** for **continued SOS-only + REAL_S1_V1 audit work** (adapters, leakage scan, label harmonisation, PALSAR vs Sentinel separation).

---

## 10. Outstanding blockers

1. Download GlobalOSD **image** archive (100k+ patches) — separate from shapefiles.
2. Fix ASF GRD download path (datapool zip not returned to local path).
3. HyP3: explicit approval + one RTC product + compatibility sheet.
4. OSCAR: PO.DAAC or Harmony support ticket; retry subset.
5. Full REAL_S1_V1 **2984** samples — needs full 7z extraction / Colab, without touching locked Part III rules.
6. Cross-dataset duplicate & scene-leakage audit across SOS ∩ GlobalOSD ∩ REAL_S1.

**Training remains disabled until explicit approval after blockers 1–6 are addressed.**
