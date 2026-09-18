# MARINeX — Project Progress & Research Audit

> **Audit type**: Code + artifact tree scan (read-only) + lightweight test runs.
> **Status legend**: ✅ VERIFIED COMPLETE · 🟡 IMPLEMENTED — NOT FULLY VALIDATED ·
> 🟠 PARTIALLY IMPLEMENTED · 🔴 BLOCKED · ⚪ PLANNED · ❓ UNKNOWN/NOT MEASURED.

---

## 1. Document purpose

This document is the single handoff for anyone (human or agent) resuming MARINeX
work. It distinguishes **implemented** (code/pipeline exists), **validated**
(numbers exist from code that actually ran), and **planned** (documented, no
artifact). It is grounded in the repo tree, git history, generated artifacts, and
test runs performed on **2026-09-17**; nothing is asserted without artifact
evidence per project rules (no fabricated metrics/data).

The machine-readable companion is `docs/MARINEX_PROJECT_PROGRESS.json` (§36).

## 2. Date, time, operator

- Audit date: **2026-09-17** (environment `Thu Sep 17 2026`).
- Host: Windows PowerShell 5.1; repo root `C:\Users\veere\Desktop\MARINeX`.
- Operator env: Python `3.13.3` (`.venv`), torch `2.14.0+cpu`, 16 CPU cores,
  **no CUDA GPU**.
- Test runs executed during this audit: `ml/tests` 26 passed; `backend/tests`
  35 passed (§21).

## 3. Git state

- Branch `main`; **HEAD `71269a7`** "MARINeX: add project status handoff document (SIH26143)".
- Prior commits (newest→oldest): `29771ed` final validation report · `d681f33` +
  `6294b78` quality-gate marks · `9698eb6` final research validation ·
  `8f5a18d` ML validation stage/uncertainty/Explainability UI · `f764d88`
  incident pipeline + frozen UNet campaign · `59e46df` initial suite.
- Working tree is **dirty: 24 entries uncommitted** — the entire REAL_S1_V1
  real-data foundation (see §8/§24). The synthetic baseline is fully committed.
- `git ls-files` = **775 tracked files**. No `*.pt`, `*.db`, `*.parquet`, `*.7z`
  checkpoints are tracked; the committed synthetic datasets are small PNG
  patches (120 primary + 40 external). The `.gitignore` diff adds
  `marinex_data/`, `.marinex_data/`, `artifacts/`.

## 4. Executive summary (+ completion % caveat)

- **Synthetic baseline (SIH26143)**: ✅ COMPLETE and **FROZEN**. U-Net winner,
  threshold 0.70, temperature 0.2262, test IoU 0.8857 / Dice 0.9394, ECE
  0.173 → 0.0046. 42/42 quality-gate items documented complete. Re-verified
  this audit: backend 35/35, ML 26/26.
- **Real-data foundation (REAL_S1_V1, new, uncommitted)**: ✅ asset
  acquisition + validation COMPLETE at **pilot scale**. 3020-row manifest,
  **36 verified image/mask pairs** on disk, 0 invalid, group-aware split
  1798/386/386/450 with LOCKED_TEST Part III (450), leakage audit PASS,
  inspection (oil mask foreground fraction mean 1.077%) + validation reports.
- **Real-data MODEL TRAINING**: ⚪ **NOT STARTED.** `scripts/real_s1_train.py`
  exists (tiny/baseline stages, CPU-capable) but **no real run has produced
  metrics** → all real-model numbers are `NOT YET MEASURED`.
- **Completion %**: ANY single percentage for this repo is **not reliable**
  and must be discarded. Use per-subsystem tables (§6–§23) instead. A rough
  felt estimate across all subsystems is ~55–60%, dominated by the finished
  synthetic campaign and a real-data pipeline that is validated up to (not
  including) model training.

## 5. Vision staged map (documented vision vs reality)

| Stage | Vision | Actual state |
| --- | --- | --- |
| 0 Foundation | Synthetic data + classical baseline | ✅ done (frozen campaign) |
| 1 Detection ML | UNet/SegFormer/UNet++ winnowing | ✅ done on synthetic; ⚪ real |
| 2 Confidence/calib | Threshold + temperature scaling | ✅ done (synthetic) |
| 3 Robustness | Perturbation, multi-seed, cross-dataset | ✅ done (synthetic) |
| 4 Real-data pivot | REAL_S1_V1 acquisition + validation | 🟡 pilot done; full 40 GB corpus ⚪ |
| 5 Real training | tiny overfit → baseline → campaign | ⚪ not started anywhere |
| 6 Scale/infra | Colab, learnpulse, PostGIS, AIS day-archive | 🔴/⚪ (§16–§18, §32) |

## 6. Architecture components (status table)

| Component | Status | Evidence |
| --- | --- | --- |
| Backend FastAPI `/api/v1/*` | ✅ | `backend/app/api/v1/` 18 routers; tests 35/35 |
| SQLite `marinex.db` | ✅ | file present (240 KB), default `DATABASE_URL` |
| PostGIS / PostgreSQL | 🔴 | `USE_POSTGIS=false` default; Docker daemon offline; NOT verified |
| Frontend React/Vite/TS | ✅ | 12 pages, MapLibre/Recharts/Zustand; build PASS (documented) |
| DuckDB AIS query engine | 🟡 | `data/processed/ais/ais_query.duckdb` + 1 demo partition exist |
| Detection service (mock/classical/prod-ML) | ✅ | `backend/app/services/detection/*` |
| Prod ML adapter (loads frozen UNet) | ✅ | `production_ml.py` + `models/production/metadata.json` |
| Attribution engine (rule-based) | ✅ | `backend/app/services/attribution/engine.py`, docs |
| Evidence graph | ✅ | service + frontend page |
| Drift simulation | 🟡/🔴 | `drift/service.py` Lagrangian Monte-Carlo base; OpenDrift **not installed** |
| ML training toolkit | 🟡 | `ml/train.py`, `training/*`, campaign runner ran on CPU (synthetic) |
| Explainability | ✅ | Occlusion + GradCAM, validation docs |
| Containers | 🔴 | `docker-compose.yml` (db/backend/frontend) — daemon offline; unverified |

## 7. Repo tree snapshot (top level, this audit)

```
backend/   FastAPI app (api/v1, core, models, repositories, schemas, services, tests)
frontend/  Vite+React+TS SPA (src/pages: 12 pages; deps: maplibre, recharts, zustand)
ml/        14 subpackages: ais, calibration, data, data_audit, evaluation,
           explainability, features, hard_negative_mining, inference, losses,
           models, tests, training, utils
   ml/data/real/   dataset.py, inspect.py, manifest_build.py, scene.py,
                   storage.py, validate.py, verify.py, zenodo.py (NEW foundation)
configs/   data/real_s1_v1.yaml, datasets/*, environments/local.yaml,
           training/{segformer,unet_plus_plus}.yaml   (NO unet.yaml — §26)
scripts/   33 entrypoints incl. real pipeline: fetch/build/verify/validate/
           inspect/split/audit_real_s1*, real_s1_train.py, build_real_s1_reports.py
models/    best_model/ (unet 31.1 MB, segformer 6.4 MB, lookalike clf 1.7 MB),
           production/metadata.json, campaign/ (23 .pt + 23 .done, SYNTHETIC)
data/      manifests/, splits/, pairs/real_s1/, datasets/ (synthetic PNG),
           processed/ (detection json/npz, ais duckdb+parquet), raw/.gitkeep
experiments/  reports/{dataset_validation_report.md, split_report.md}
             (runs/ does not exist yet)
artifacts/ real_s1/ + real_s1_inspection/ (verification_report.json,
           LEAKAGE_AUDIT.md, dataset_summary.{csv,json}, panels/*.png)
reports/   40+ files: FINAL_ML_REPORT.md, calibration*.json, robustness/,
           scene_level, slick_size, lookalike, error_taxonomy, ais_*, drift_*,
           dataset audits, cross_dataset (all SYNTHETIC era)
docs/      32 files: REAL_S1_DATASET, REAL_S1_LABEL_SEMANTICS,
           REAL_DATA_ARCHITECTURE, QUALITY_GATE, FINAL_REPORT, DRIFT*, AIS*,
           ML_EXPLAINABILITY*, REMOTE_TRAINING, SECURITY/DEPENDENCY_AUDIT
marinex.db  SQLite demo DB (must not be committed)
```

## 8. ML pipeline statuses

| Pipeline stage | Synthetic (frozen) | Real (REAL_S1_V1) |
| --- | --- | --- |
| Data acquisition | ✅ 120+40 patches | 🟡 **pilot 36+36 verified**; full corpus 3020 ⚪ (image archives `not_downloaded`) |
| Manifest / catalog | ✅ `data/manifests/*.json` | ✅ `REAL_S1_V1.csv` 3020 rows; `configs/data/real_s1_v1.yaml` |
| Verification (md5/CRC) | ✅ | ✅ pilot 36 images+36 masks; mask 7z md5 OK; image 7z n/a |
| Pair validation | ✅ | ✅ 36 valid / 0 invalid |
| Dataset inspection/QA | ✅ `sar_dataset_report.*` | ✅ `dataset_summary.*` + panels |
| Split (group-aware, leakage) | ✅ 80/20/20 | ✅ 1798/386/386/450; Part III LOCKED_TEST; audit PASS |
| Augmentation | ✅ physical SAR aug | 🟡 `RealS1Dataset` supports augment (unvalidated output) |
| Training entrypoint | ✅ `ml/train.py`, campaign runner | 🟡 `scripts/real_s1_train.py` written, **never executed** |
| Metrics | ✅ measured (synthetic) | ❓ `NOT YET MEASURED` |
| Calibration/threshold | ✅ T=0.2262, th=0.70 (VAL only) | ⚪ not started |
| Explainability | ✅ Occlusion/GradCAM | ⚪ planned on real inference |
| Drift attribution | 🟡 engine + docs | ⚪ |

## 9. Dataset status — VERIFIED vs REPORTED vs UNKNOWN

**VERIFIED DATA (this audit / run artifacts):**
- REAL_S1_V1 manifest: 3020 rows = oil 1200 + no_oil 685 + lookalike 685 +
  LOCKED_TEST 450 (150/class). `data/manifests/REAL_S1_V1.csv`.
- Pilot on disk: **36 images + 36 masks** (`$MARINEX_DATA_ROOT/.../manifests/acquisition_fence.json`).
  Verified: 36 image/mask pairs valid, dims 2048×2048; images float32 (VV,VH);
  oil masks foreground fraction mean 1.0768% (range 0.19–2.40%); no_oil &
  lookalike masks are **all-zeros by design**.
- Split (seed 42, group-aware at `parent_scene_id`; Part III = LOCKED_TEST):
  TRAIN 1798 (oil 851/lookalike 478/no_oil 469), VAL 386, TEST 386, LOCKED 450.
- Downloaded-pilot assignments (CSV): 26 TRAIN / 7 VAL / 3 TEST.
- Leakage audit: `artifacts/real_s1/REAL_S1_V1_LEAKAGE_AUDIT.md` PASS, overlap 0.

**REPORTED (documented, re-verifiable):** synthetic `sentinel1-primary`
120 patches (80/20/20), `sentinel1_external` 40; AIS validation reports.

**UNKNOWN / NOT MEASURED / NOT PRESENT:**
- Full 3020-pair corpus NOT downloaded on this host (image 7z ≈ 22.9–40.7 GB; md5 `not_downloaded`).
- No model trained on real data ⇒ no real IoU/Dice/calibration; write
  `NOT YET MEASURED`.
- Real images carry **no CRS/georeference** (collection limitation) ⇒ never emit
  invented coordinates; `georeferenced=false`, `crs=null`.

## 10. Split status

- Synthetic: TRAIN 80 / VAL 20 / TEST 20, parent-scene group-aware, **zero
  leakage** (`reports/final_leakage_audit.*`).
- Real: TRAIN 1798 / VAL 386 / TEST 386 / LOCKED_TEST 450 (JSON keys
  lowercase; consumers normalize to UPPERCASE). Grouping policy: each
  2048×2048 image product is the atomic unit (true acquisition scene id not
  provided). TEST is locked; LOCKED_TEST (Part III) is never used for
  fitting/tuning/calibration.

## 11. Experiment history (measured, real runs only)

| Run | Status | Metrics |
| --- | --- | --- |
| Synthetic campaign (UNet/UNet++/SegFormer × losses × channels × aug × preproc) | ✅ frozen @ `f764d88`, device cpu | Selected UNet (VV_VH_DIFF, bce_dice): **test IoU 0.8857, Dice 0.9394, P 0.9080, R 0.9731, FPR 0.0041, obj F1 0.7901** |
| Calibration (T scaling) | ✅ | T=0.2262389063835144, ECE 0.17348→0.00455, Brier 0.03296→0.00247 |
| Multi-seed (42/123/999) | ✅ | val IoU 0.9459/0.9358/0.9265 |
| Robustness (7 perturb.) | ✅ | worst: +3dB shift IoU 0.303; speckle 0.4432 |
| Cross-dataset (Singapore Strait, external) | ✅ | IoU 0.8487, Dice 0.9181 |
| Hard-negative retrain | ✅ | unet+HN IoU 0.7188 (regressed vs UNet) |
| Two-stage (SegFormer+Lookalike Clf) | ✅ | test IoU 0.8769, ECE 0.0044 |
| Real pilot pipeline (manifest→verify→validate→inspect→split→audit→reports) | ✅ 2026-09-16/17 | 3020 manifest, 36/36 pairs valid, split PASS, leakage PASS |
| **Real tiny-overfit / baseline UNet** | ⚪ **NOT RUN** | `NOT YET MEASURED` (`experiments/runs/` empty) |

## 12. Device availability

- Host: **CPU only** — `torch.cuda.is_available() == False`, 16 cores.
  All synthetic campaign numbers are CPU-measured (`FINAL_ML_REPORT.md` device `cpu`).
- GPU/Colab: `notebooks/` does NOT exist on this host (§32); Colab strategy
  documented in `docs/REMOTE_TRAINING.md`.

## 13. Model status

| Model artifact | Status |
| --- | --- |
| `models/best_model/marinex_unet_v1.pt` (31.1 MB) + `production/metadata.json` | ✅ FROZEN, committed config; **DO NOT TOUCH** |
| `marinex_segformer_v1.pt` (6.4 MB), `marinex_lookalike_classifier_v1.pt` (1.7 MB) | ✅ frozen synthetic (DO NOT TOUCH) |
| `models/campaign/*` 23 `.done` + 23 `.pt` | ✅ synthetic campaign archive (frozen) |
| Real-data UNet | ⚪ no checkpoint; `real_s1_train.py` produces to `experiments/runs/` |

## 14. Metrics status — implemented vs measured

- **Metrics module is single-source**: `ml/evaluation/metrics.py`
  (IoU/Dice/P/R/FPR/FNR/BalancedAcc + PR/ROC AUC). ✅ never recompute inline.
- **Measured on synthetic**: yes — every number in §11; `reports/*.csv`.
- **Measured on real**: ❓ **NOT YET MEASURED**. Any real-model metric string
  must state `NOT YET MEASURED` until `real_s1_train.py` actually runs.
- Losses/calibration implemented: `ml/losses/segmentation_losses.py`
  (BCE/Dice/BCE+Dice/focal/Tversky); `ml/calibration/*` (TempScaling, threshold
  sweep on VAL only). Calibration numbers exist only for synthetic.

## 15. Explainability status

- ✅ Implemented: `ml/explainability/methods.py` (`OcclusionSensitivity`,
  `GradCAM`, dispatch `compute_explainability`).
- ✅ Backend adapter: `backend/app/services/detection/explainability.py`;
  API route `/api/v1/explainability`.
- ✅ UI: `frontend/src/pages/ExplainabilityPage.tsx`.
- ✅ Validation: `docs/ML_EXPLAINABILITY_VALIDATION.md` + `ML_EXPLAINABILITY.md`
  (synthetic-era). Real-image explainability: ⚪ planned.

## 16. GIS status

- Backend geometry utilities (`app/utils/geo.py`: haversine, convex hull
  GeoJSON) validated by `backend/tests/test_geometry.py` (35/35 suite).
- Frontend MapLibre map rendering implemented.
- PostgreSQL/PostGIS: 🔴 never verified this session (Docker offline);
  default is SQLite (`USE_POSTGIS=false`).
- **Real Sentinel-1 collection has NO CRS** — pixel-domain only; do not emit
  geographic coordinates from real data; keep `georeferenced=false`.
- Geospatial export of synthetic detections exists (`ml/inference/geojson_export.py`).

## 17. Drift engine status

- ✅ Implemented: `backend/app/services/drift/service.py` —
  **Lagrangian Monte-Carlo** base engine (GIS-grid random-walk) with
  deterministic seed behavior; endpoints `/api/v1/drift`.
- ✅ Synthetic validation artifacts exist: `reports/drift_sanity_results.json`
  (eastward/northward/zero-forcing), `drift_sensitivity.csv`,
  `tests/test_drift_service.py` PASS.
- 🔴 OpenDrift / OpenOil: interface declared (`ABC`), engine **not installed /
  not validated** — do not claim OpenDrift-verified.

## 18. AIS status

- ✅ Implemented: `ml/ais/` (engines), backend providers
  (`mock_provider`, `csv_provider`), API `/api/v1/ais`, frontend `AISAnalysisPage`.
- ✅ Synthetic/demo validation: `reports/ais_quality_report.md`,
  `ais_benchmark.json`, `ais_trajectory_validation.json`; `test_ais_provider.py`
  and `test_ais.py` pass.
- 🟡 DuckDB engine present: `data/processed/ais/ais_query.duckdb` + one demo
  parquet partition (`year=2026/month=3/day=1`).
- ⚪ Full **MarineCadastre day archive** (`ais-2024-12-25.parquet` ≈ 178 MB):
  **NOT present on this host** (`$MARINEX_DATA_ROOT/raw/ais` empty). Plan only
  (`docs/MARINECADASTRE_AIS.md`, AIS_PIPELINE, AIS_VALIDATION).

## 19. Backend API status

- ✅ FastAPI app; 18 routers under `backend/app/api/v1/` (ais, attribution,
  demo, detection, drift, environment, evidence, explainability, health,
  incidents, investigations, jobs, ml, reports, scenes, slicks, vessels + router).
- ✅ **`pytest backend/tests` → 35 passed** (re-verified 2026-09-17): api
  endpoints, detectors, attribution scoring, drift, e2e, geometry, incident
  pipeline, uncertainty/quality, demo+ml, ais provider.
- ✅ Repository layer + async jobs + SQLAlchemy models present.
- ⚪ Live Postgres backend never exercised (SQLite default).

## 20. Frontend status

- ✅ Vite + React 18 + TypeScript + Tailwind + MapLibre + Recharts + Zustand;
  12 pages (Dashboard, Detection, Scenes, Candidates, Investigation, Evidence,
  Explainability, Model Intelligence, AIS Analysis, Drift, Reports, Settings).
- ✅ Production build PASS documented in QUALITY_GATE (item 3) and prior runs;
  **not re-run in this audit** (heavy). `npm run build` = `tsc && vite build`.

## 21. Test status (exact commands, THIS audit)

```
& ".venv\Scripts\python.exe" -m pytest ml\tests -q            # 26 passed
& ".venv\Scripts\python.exe" -m pytest backend\tests -q       # 35 passed
```

- ML cwd runs: 26 passed (19 synthetic units + 7 real-foundation:
  manifest/verify/validate/scene/leakage fixtures updated for mask paths).
- Frontend build: documented PASS (QUALITY_GATE #3, #2 = `tsc --noEmit`).

## 22. Quality gate

- `docs/QUALITY_GATE.md`: **42/42 items `[x]`** (synthetic freeze era).
  Not re-run wholesale in this audit beyond §21; items 1–17 re-verified from
  artifacts/tests. Real-data training-related gates do not yet exist.

## 23. Infrastructure status

| Service | Status |
| --- | --- |
| `docker-compose.yml` (db/backend/frontend) | 🔴 Docker daemon offline; **NOT verified** |
| PostgreSQL + PostGIS | 🔴 unverified; SQLite active |
| DuckDB (AIS) | 🟡 demo seed; no full day-archive |
| Git LFS / blob storage | not used (bulk data excluded via `.gitignore`) |
| `$MARINEX_DATA_ROOT` | ✅ `C:\Users\veere\marinex_data` (fence file present) |

## 24. Git audit

- HEAD `71269a7`; synthetic era fully committed with per-commit gates.
- **24 uncommitted changes = real-data foundation** (planned for one PR):
  `.gitignore` (+real-data ignores), `AGENTS.md`, `configs/data/{real_s1_v1.yaml,
  datasets/*}`, `data/manifests/REAL_S1_V1.csv`(+real json),
  `data/pairs/`, `data/splits/real_s1_v1_split.json`, `docs/{REAL_DATA_ARCHITECTURE,
  REAL_S1_DATASET, REAL_S1_LABEL_SEMANTICS, MARINECADASTRE_AIS}.md`,
  `experiments/`, `ml/data/real/*`, `ml/tests/test_real_s1_foundation.py`,
  `scripts/{fetch,build_real_s1_manifest,verify_real_s1,
  validate_real_s1_pairs,inspect_real_s1,split_real_s1,audit_real_s1,
  build_real_s1_reports,real_s1_train}.py`.
- No secrets, `.pt` checkpoints, or large binaries are tracked (verified via
  `git ls-files`). `git status` clean audit completed after the 24 entry check.

## 25. Blockers (present, hard)

1. 🔴 **No GPU** on host — real training is CPU-only; scientific campaign
   requires Colab (docs/REMOTE_TRAINING).
2. 🔴 **Disk** (~8 GB free) — full REAL_S1_V1 corpus (≈10 GB masks
   uncompressed, image 7z 22.9–40.7 GB) cannot be extracted/downloaded here.
3. 🔴 **Docker/PostGIS offline** — cannot claim PostGIS verified.
4. ⚪ MarineCadastre AIS day-archive not present on host.
5. ⚪ `notebooks/marinex_ml_colab.ipynb` referenced by AGENTS/docs but the
   `notebooks/` dir is absent.

## 26. Non-features / technical debt

- `AGENTS.md` documents `ml\training\train.py --config configs/training/unet.yaml`
  — **neither file exists** (entrypoints are `ml/train.py`, `ml/evaluate.py`;
  configs are `segformer.yaml`, `unet_plus_plus.yaml`). Fix the doc or add the files.
- Split JSON keys lowercase vs consumers expecting UPPERCASE (normalized in
  `dataset.py`/`real_s1_train.py`/`split_real_s1.py` — add a test asserting invariants).
- First full-mask extraction attempt consumed the disk (recovered); fetch tool
  now does subset extraction — document the "never full-extract on dev host" rule.
- No real-data run registry (`experiments/runs/`) yet; first run will create it.
- Doc/feature drift on `CURRENT_STATE.md`, `DATASETS.md`, `DATA_ARCHITECTURE.md`
  vs new real pipeline (audit them against §8).

## 27. Achievements (verified)

- ✅ Complete frozen synthetic campaign (UNet winner) with calibration,
  robustness, scene-level, slick-size, look-alike, geometry, cross-dataset,
  error-taxonomy reports — all CPU-measured.
- ✅ 42/42 quality-gate items.
- ✅ REAL_S1_V1 foundation: 3020-row manifest, 36/36 verified pilot pairs,
  group-aware split with LOCKED_TEST, leakage audit PASS, inspection + validation
  reports, `RealS1Dataset` + training script + updated test fixtures.
- ✅ Backend 35/35, ML 26/26 verified this audit.

## 28. Not-yet-validated (honest list)

- Real-data model training (tiny overfit / baseline) — NO metrics exist.
- Full-corpus acquisition (3020 pairs) — image archives `not_downloaded`.
- OpenDrift integration, PostGIS, Docker compose, Colab notebook, full AIS day-archive.
- Real-data explainability/calibration/robustness — planned after baseline.

## 29. Ranked roadmap + RECOMMENDED NEXT EXPERIMENT

Ranked (highest info-per-effort):
1. **Real tiny-overfit** on the 36 verified pilot pairs (validates the real
   data-loading + training loop end-to-end on CPU).
2. Real baseline UNet on TRAIN (early-stop on VAL, threshold on VAL) → first
   real metrics file + run registry.
3. Optional CPU checkpoint of pilot segmentation → first explainability pass.
4. Colab expansion to full corpus (§32) then full campaign.

> 🎯 **EXACTLY ONE recommended next experiment**: **real-data TINY OVERFIT** —
> `scripts/real_s1_train.py --stage tiny` (≈25 epochs, 16 crops/image, 1 tile of
> TRAIN downloaded subset, expect near-100% train Dice/IoU as a sanity bound).
> Gate: train metrics → saturation AND val-raster inference runs end-to-end.
> Do **not** start it in this audit; it is the next session's first action (§31c).

## 30. Decision tree

```
real tiny overfit 🎯
 ├─ train ≈ 1.0 IoU/Dice? ──► yes → baseline UNet (VAL early stop + VAL threshold)
 │                                    ├─ VAL IoU > 0?  → try SegFormer baseline later
 │                                    └─ fails        → debug loader/stats → fix → re-run
 └─ no / crash → trace loader/normalization/mismatched-dim → fix → re-run
                                                            (do NOT download new data yet)
Real campaign (later): full corpus via Colab (§32); GPU recommended;
threshold/calibration on VAL ONLY; TEST + LOCKED_TEST untouched until frozen.
```

## 31. Exact commands (repo root, Windows PowerShell, venv python)

```powershell
# a) Environment + data root (must be set; fence file already present)
$env:MARINEX_DATA_ROOT="C:\Users\veere\marinex_data"

# b) Tests (this audit re-verified)
& ".venv\Scripts\python.exe" -m pytest ml\tests -q
& ".venv\Scripts\python.exe" -m pytest backend\tests -q

# c) 🎯 NEXT EXPERIMENT — real tiny overfit (do NOT run until next session go-ahead)
& ".venv\Scripts\python.exe" scripts\real_s1_train.py --stage tiny --epochs 25 --crops 16
#    then baseline:
& ".venv\Scripts\python.exe" scripts\real_s1_train.py --stage baseline --epochs 60

# d) Pipeline stages (already run at pilot scale; idempotent/re-run safe)
& ".venv\Scripts\python.exe" scripts\fetch_real_s1.py --k 12        # idempotent, done
& ".venv\Scripts\python.exe" scripts\build_real_s1_manifest.py
& ".venv\Scripts\python.exe" scripts\verify_real_s1.py
& ".venv\Scripts\python.exe" scripts\validate_real_s1_pairs.py
& ".venv\Scripts\python.exe" scripts\inspect_real_s1.py
& ".venv\Scripts\python.exe" scripts\split_real_s1.py
& ".venv\Scripts\python.exe" scripts\audit_real_s1.py
& ".venv\Scripts\python.exe" scripts\build_real_s1_reports.py

# e) Produce this report's artifacts
#    docs/MARINEX_PROJECT_PROGRESS.md /.json  (these files)
```

## 32. Notebook / Colab status

- **`notebooks/` does not exist on this host.** Docs reference
  `notebooks/marinex_ml_colab.ipynb` (orchestration) and full-archive
  extraction on Colab (`docs/REAL_DATA_ARCHITECTURE.md`, `REMOTE_TRAINING.md`,
  AGENTS.md "Colab" section). ⚪ PLANNED — create the notebook when Colab work starts.

## 33. Do-not-redo (already done, verified — reuse)

- REAL_S1_V1 metadata list-only & 36-pilot fetch (`--k 12` is idempotent, skip).
- Manifest build (3020), verify/validate (36/36), inspect, split (seed 42),
  leakage audit, validation + split reports.
- Synthetic campaign (frozen) — never re-run or re-number.
- Backend/ML test suites (re-run only when code changes).

## 34. Safe-to-change vs DO-NOT-TOUCH

**DO NOT TOUCH (frozen/committed):**
- `models/best_model/*`, `models/production/metadata.json`,
  `models/campaign/*` (synthetic frozen artifacts).
- Reported synthetic numbers/threshold/T (§11), `reports/final_*`,
  `FINAL_ML_REPORT.md`, lockfile of test set.
- Committed `data/datasets/sentinel1_{primary,external}/` PNG collections.

**Safe to change (additive, new work):**
- `ml/data/real/*`, `scripts/real_s1_*.py`, `configs/data/real_s1_v1.yaml`,
  `data/manifests/REAL_S1_V1.csv`, `data/splits/real_s1_v1_split.json`,
  `experiments/runs/`, `backend` additions — keep existing modules unmodified.
- NEVER commit bulk data; everything large lives under `$MARINEX_DATA_ROOT`.

## 35. Important files

Core: `AGENTS.md`, `PROJECT_STATUS.md`, `docs/FINAL_REPORT.md`,
`docs/QUALITY_GATE.md`, `docs/REAL_S1_DATASET.md`,
`docs/REAL_S1_LABEL_SEMANTICS.md`, `docs/REAL_DATA_ARCHITECTURE.md`,
`docs/MARINECADASTRE_AIS.md`, `docs/ML_EXPERIMENT_PROTOCOL.md`.
Models: `models/best_model/marinex_unet_v1.pt`, `models/production/metadata.json`.
Code: `ml/evaluation/metrics.py`, `ml/data/real/{manifest_build,verify,validate,
scene,inspect,dataset,zenodo,storage}.py`, `scripts/real_s1_train.py`,
`ml/training/*`, `backend/app/services/detection/production_ml.py`.
Real artifacts: `artifacts/real_s1/verification_report.json`,
`artifacts/real_s1/REAL_S1_V1_LEAKAGE_AUDIT.md`,
`artifacts/real_s1_inspection/dataset_summary.json`,
`experiments/reports/{dataset_validation_report,split_report}.md`,
`data/splits/real_s1_v1_split.json`, `data/manifests/REAL_S1_V1.csv`.
Data root: `C:\Users\veere\marinex_data\manifests\acquisition_fence.json`.

---

## 36. Machine-readable companion

→ `docs/MARINEX_PROJECT_PROGRESS.json` (same facts, structured).

## 37. Open action items (from this audit)

1. Commit the 24-file real-data foundation (after go-ahead) — single PR.
2. Fix stale `AGENTS.md` train/config references (§26).
3. Run 🎯 real tiny-overfit in next session (§29/§31c) and record metrics.
4. Re-verify Docker/PostGIS only if daemon online; otherwise keep 🔴 status.
5. Align `CURRENT_STATE.md`/`DATASETS.md`/`DATA_ARCHITECTURE.md` with real pipeline.

## 38. Open questions

- Will Colab GPUs be provisioned for the full-corpus campaign, or CPU baseline first?
- Should real-data runs enforce the same freeze workflow (threshold on VAL,
  T-scaling on VAL) before TEST is ever touched?
- Who owns the MarineCadastre AIS day-archive fetch and where does it land?

## 39. Sign-off / status legend

Legend: ✅ VERIFIED COMPLETE · 🟡 IMPLEMENTED — NOT FULLY VALIDATED ·
🟠 PARTIALLY IMPLEMENTED · 🔴 BLOCKED · ⚪ PLANNED · ❓ UNKNOWN/NOT MEASURED.
Audit executed 2026-09-17 (env date). All quantitative claims trace to artifacts
listed above; unmeasured statements are labelled `NOT YET MEASURED`.