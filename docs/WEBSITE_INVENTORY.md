# MARINeX Website & Backend Inventory

Read-only audit of `C:\Users\veere\Desktop\MARINeX` (`2026-12-27`). No existing code, data, or models modified; no GPU/training; no TEST/Part III opened; no `.env` values printed. Unexecuted items are marked **unverified**.

## 1. Stack, Layout & Versions
- **Frontend (`frontend/`)**: React 18.3.1, TS 5.7.3, Vite 6.1.0, Tailwind 3.4.17, React Router 6.29.0, Zustand 5.0.15, Axios 1.7.9, MapLibre GL 6.9.0, Recharts 2.15.1, Lucide 0.475.0, Motion 13.2.0 (`frontend/package.json`). Node v22.14.0, npm 10.9.2. Dirs: `src/pages/`, `src/layouts/`, `src/components/`, `src/services/api.ts`, `src/store/useMarinexStore.ts`, `src/styles/`.
- **Backend (`backend/`)**: FastAPI 0.162.0 (pinned `0.115.12` in `backend/requirements.txt`), Uvicorn 0.54.0, Pydantic 2.14.1, SQLAlchemy 2.1.6, Alembic 1.20.1, psycopg2 2.9.13, geoalchemy2 0.21.0, shapely 2.2.0, numpy 2.5.2, pandas 3.1.0, scikit-learn 1.9.1, scipy 1.18.1, Pillow 12.3.0, python-multipart 0.0.33, httpx 0.28.1, pytest 9.1.1. Python 3.12.3 (`.venv312`). Optional installed: `torch 2.14.1+cu126`, `cv2 5.0.0`, `xarray 2026.9.0`, `netCDF4 1.7.5.1.post1`, `duckdb 2.0.0`, `pyarrow 25.0.1`, `asf_search 14.1.0`, `hyp3_sdk 7.7.8`, `copernicusmarine 2.5.2`, `cdsapi`. **Missing in `.venv312`**: `rasterio`, `earthaccess`, `openai`.
- **Database**: Default SQLite `sqlite:///./marinex.db` (`backend/app/core/config.py`); optional PostGIS `16-3.4` (`docker-compose.yml`). DuckDB AIS cache: `data/processed/ais/ais_query.duckdb` (274 KB, 20 rows). Three SQLite files exist: root `marinex.db` (2.7 MB, populated), `backend/marinex.db` (352 KB, empty), `frontend/marinex.db` (225 KB, empty).
- **Env var names only**: Root `.env`: `ENVIRONMENT`, `DEBUG`, `DATABASE_URL`, `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`, `ASF_HYP3_ENABLED`, `NASA_OSCAR_ENABLED`, `NASA_HARMONY_ENABLED`, `NASA_GIBS_ENABLED`, `GFW_API_TOKEN`, `CDS_API_URL`, `CDS_API_KEY`, `COPERNICUS_MARINE_USER`, `COPERNICUS_MARINE_PASSWORD`. `frontend/.env`: `VITE_CARTO_API_KEY`, `VITE_MAP_STYLE_URL`. `frontend/.env.local`: `MARINEX_BACKEND_PROXY`, `VITE_ARCGIS_API_KEY`.
- **Infra**: Docker 29.6.2 installed; port 5432 listening (PostGIS **unverified**). Ports 8000, 5173, 4173, 8765 closed.

## 2. Running Locally & Status
- Script: `powershell -File scripts/start_marinex_dev.ps1` (starts `.venv312\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --host 127.0.0.1 --port <proxy|8000>` and `npm run dev` on `:5173`). `frontend/vite.config.ts` auto-spawns `.venv312` backend (`CUDA_VISIBLE_DEVICES=-1`) and proxies `/api`.
- **Verified today**: `cd frontend && npx tsc --noEmit` -> exit `0`. Importing `app.main:app` in `.venv312` with `CUDA_VISIBLE_DEVICES=-1` -> OK (157 OpenAPI paths: routers mounted at `/api/v1` and `/api`).
- **Unverified**: live server startup, `npm run build`, `docker compose up`, full `backend/tests`. Separate `.venv` lacks `pydantic` and fails collecting `ml/tests/test_ais_regional_audit.py`.

## 3. Pages (`frontend/src/App.tsx`, `frontend/src/pages/`)
No new screenshots captured (dev server not started; prior captures in `frontend/reports/ocean_theme/`). Legacy redirects: `/scenes`, `/investigation`, `/drift`, `/ais`, `/candidates`, `/reports`, `/evidence-graph`.

| Route | Component | Shows & Data Source |
|---|---|---|
| `/` | `LandingPage.tsx` | Marketing overview. **Static.** |
| `/app` | `DashboardPage.tsx` | Health, KPIs, `MapWorkbench`, `PipelineStepper`. **DB/DEMO.** |
| `/investigations` | `InvestigationsListPage.tsx` | Incidents/investigations table. **DB/DEMO.** |
| `/investigations/:id` | `InvestigationDetailPage.tsx` | Map, slick, candidates, env, drift, AIS. **DB/DEMO/fallback.** |
| `/detection` | `DetectionPage.tsx` | Scene picker, threshold, `ComparisonSlider`, HyP3, SOS-VV & Cantarell-V3 panels. **Real ML** (PNG sample) / **experimental upload**. |
| `/intelligence/drift` | `DriftPage.tsx` | Hindcast runner. **Synthetic/DEMO forcing** (`require_demo_slick`). |
| `/intelligence/ais` | `AISAnalysisPage.tsx` | Vessel list, track/SOG/COG charts. **CSV/sample** (5 vessels, 20 pts) or Parquet. |
| `/intelligence/attribution` | `CandidatesPage.tsx` | V2 attribution, candidate cards, compare. **Rule-based DB/CSV/DEMO.** |
| `/evidence` | `EvidenceGraphPage.tsx` | Evidence ledger + `DemoCaseBar`. **DB/DEMO.** |
| `/evidence/reports` | `ReportsPage.tsx` | Printable slick forensic report. **DB/DEMO.** |
| `/satellite-discovery` | `SatelliteDataDiscoveryPage.tsx` | ASF Sentinel-1 search, footprints, download queue. **Live ASF API.** |
| `/research` | `ResearchDataSourcesPage.tsx` | Earthdata registry, auth status, probe. **Live probe/static.** |
| `/model-intelligence` | `ModelIntelligencePage.tsx` | Model card, validation, REAL_S1 track; polls `127.0.0.1:8765/api/status`. **File-backed/offline.** |
| `/explainability` | `ExplainabilityPage.tsx` | Validation summary & verdicts. **File-backed JSON.** |
| `/settings` | `SettingsPage.tsx` | Local preview sliders, theme toggle, health. **Hardcoded local state.** |

## 4. API Endpoints (`backend/app/api/v1/`, 84 unique routes)
Mounted at `/api/v1` and `/api` (`backend/app/main.py`). All 53 calls in `frontend/src/services/api.ts` match backend routes (**0 missing**). `ModelIntelligencePage.tsx` also calls `http://127.0.0.1:8765/api/status` (external dashboard).

**Called by UI (50 routes; `unused` = exported in `api.ts` but no page calls it)**:
`GET /health`; `GET /scenes`, `GET /scenes/{scene_id}`; `GET /slicks`, `GET /slicks/{slick_id}`, `GET /environment/{slick_id}`; `POST /detection/run/{scene_id}`; `POST /drift/{slick_id}/simulate`, `GET /drift/{slick_id}`; `GET /ais/corridor/all`, `GET /ais/trajectories/{vessel_id}`, `GET /ais/coverage`(unused); `POST /attribution/{slick_id}/run`(unused), `GET /candidates/{slick_id}`, `POST /attribution/v2/{slick_id}/run`, `GET /attribution/v2/{slick_id}/latest`; `GET /investigations`, `GET /investigations/{slick_id}`, `PATCH /investigations/{slick_id}`(unused); `POST /reports/{slick_id}/generate`, `GET /reports/{slick_id}`(unused); `POST /incidents`(unused), `GET /incidents`, `GET /incidents/{incident_id}`, `POST /incidents/{incident_id}/detect`(unused), `GET /incidents/{incident_id}/evidence`, `GET /incidents/{incident_id}/origin`(unused), `GET /incidents/{incident_id}/report`(unused); `POST /demo/run-e2e`, `POST /demo/cases/{case_id}`; `GET /ml/card`, `GET /ml/validation`, `GET /ml/real-s1-track`, `GET /ml/sos-vv-track`(unused), `GET /explainability/validation`, `GET/POST /ml/sos-vv/experimental/{info,infer}`, `GET/POST /ml/cantarell-v3/experimental/{info,infer}`; `GET /earthdata/sources`, `GET /earthdata/auth/status`, `GET /earthdata/research/links`, `POST /earthdata/asf/search`, `GET /earthdata/asf/vertex-url`, `POST /earthdata/asf/downloads`, `GET /earthdata/hyp3/status`, `POST /earthdata/hyp3/jobs/rtc`, `POST /earthdata/oscar/point`, `GET /earthdata/gibs/layers`(unused), `GET /earthdata/compatibility/hyp3`(unused).

**Not called by `api.ts` (34 routes)**:
`POST /ais/query`, `GET /ais/positions`, `GET /ais/gfw/events`, `GET /ais/vessels/{identifier}/identity`, `GET /events/{event_id}`, `POST /events/{event_id}/review`, `GET /attribution/v2/runs/{run_id}`, `POST /attribution/v2/batch`, `POST /demo/seed`, `GET /detection/run/{scene_id}/details`, `GET /earthdata/asf/downloads`, `POST /earthdata/asf/downloads/{entry_id}/run`, `GET /earthdata/hyp3/jobs`, `POST /earthdata/harmony/oscar/subset`, `GET /earthdata/gibs/tiles/{layer}/{time}/{z}/{x}/{y}.jpg`, `POST /earthdata/provenance`, `GET /evidence/{incident_id}`, `POST /explainability/run`, `PATCH /incidents/{incident_id}`, `POST /incidents/{incident_id}/scenes`, `POST /incidents/{incident_id}/evidence`, `GET /incidents/{incident_id}/detection-runs`, `GET /incidents/{incident_id}/drift-reports`, `GET /incidents/{incident_id}/attribution`, `POST/GET /jobs`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/run`, `POST /pipeline/incidents/{incident_id}/slicks/{slick_id}/run`, `GET /pipeline/health`, `GET /reports/{slick_id}/markdown`, `POST /scenes/upload`, `GET /slicks/{slick_id}/geojson`, `GET /vessels/{vessel_id}`.

## 5. Detection Path & S1 Soft-Gate Plan
- **Current production** (`backend/app/services/detection/production_ml.py`): loads `models/best_model/marinex_unet_v1.pt` (exists; synthetic 3-ch `UNetBaseline`, `VV_VH_DIFF`, `SARPreprocessor(percentile)`, threshold `0.70` in `models/production/metadata.json`). Reads PIL images only (no GeoTIFF CRS/SAFE/`.npz`), whole-image forward pass, outputs `raw_mask`, `post_mask` (morph open `3x3`, min area `20 px`), `probs` via `DetectionArtifactStore`. `backend/app/api/v1/detection.py` maps polygons linearly to `scene.bounding_box` (`backend/app/utils/image.py`), silently falling back to `sentinel1_20260301_sar_sample.png` if missing.
- **Experimental**: `sos_vv_experimental.py` and `cantarell_v3_experimental.py` (checkpoints exist; 256×256 PNG uploads).
- **Adding `ml/cascade/` soft gate (opt-in)**: (1) Register `S1_SOFT_GATE` in `DetectionService._select_detector` (`service.py`), `mapUiDetectorToBackendMethod` (`api.ts`), and `DetectionPage.tsx`. (2) Adapter loads `experiments/real_s1/copilot_S1_scene_median_seed42/checkpoints/checkpoint_best.pt`, `scene_norm_ref.json`, and `experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/checkpoint_best.pt` (all exist). (3) Accept 2-band float32 dB `[VH, VV]`, run tiled 256×256 S1 on scene-median normalized input and classifier on raw clipped `[-50,10]->[0,1]` area-256, multiply `prob * p_oil`, threshold `0.50`, emit `probs`, masks, and `scene_proba`. (4) Emit `georeferenced=false, crs=null` without CRS.

## 6. Database Tables (`backend/app/models/`, 17 tables)
SQLAlchemy `create_all` in dev/SQLite; Alembic (`backend/migrations/versions/7fdce9d301d8_attribution_v2_baseline.py`) in Postgres prod. Root `marinex.db` rows: `incidents`(2, `POST /incidents`, `demo.py`), `satellite_scenes`(1, `POST /scenes/upload`, `demo.py`, `detection.py`), `oil_slicks`(1, `DetectionService`, `demo.py`), `detection_runs`(7, `DetectionService`), `drift_simulations`(151, `POST /drift/{id}/simulate` & mutating `GET /drift/{id}`), `vessels`(5)/`ais_points`(20, `demo.py`), `vessel_candidates`(5, `attribution.py`, `investigation_service.py`), `investigations`(1, `demo.py`, `PATCH /investigations/{id}`), `evidence_records`(324, `EvidenceService`). Empty(0): `async_jobs` (`jobs.py`), `spill_events`/`attribution_runs`/`vessel_identities`/`vessel_track_segments` (`attribution_v2.py`), `environmental_snapshots`/`environmental_observations` (unused by `environment.py`).

## 7. Drift, AIS & Attribution
- **Drift (`backend/app/services/drift/service.py`)**: **Partial.** v1 `MockDriftService` is DEMO-only (`require_demo_slick`), using `sample_environmental.json`/fallback. v2 `LagrangianEnsembleDriftEngine` (inside `attribution_v2.py`) requires `OPEN_METEO_ENABLED=true`, local NetCDF/ERA5/OSCAR, or `allow_demo_env_fallback=true`.
- **AIS (`backend/app/services/ais/`)**: **Partial.** Local sample CSV/DuckDB works (Mumbai 2026-03-01). `ParquetAISProvider` and `GFWAISProvider` (`GFW_API_TOKEN` present) are implemented but unexercised on default DB.
- **Attribution (`backend/app/services/attribution/`)**: **Partial.** V1 and V2 (7-component rule-based ranking + abstention + markdown) exist; evidence scoring only, not causation.

## 8. Uploads, Jobs, Auth, Errors, Tests & Deploy
- **Uploads**: `POST /scenes/upload` writes sanitized files to `backend/uploads/` (traversal-checked, no size cap/CRS validation, **no UI form**). Experimental endpoints accept multipart PNGs.
- **Jobs**: `jobs.py` uses daemon `threading.Thread` (lost on restart, unused by UI; detection job hardcodes bbox and `image_source=None`).
- **Auth**: `production_bearer_auth` (`backend/app/main.py`) enforces `MARINEX_API_TOKEN` bearer auth only when `ENVIRONMENT=production`; frontend stores token in memory only.
- **Errors**: `AppErrorBoundary`, inline banners, `401` modal, `503` Vite proxy fallback.
- **Tests/CI**: 22 files in `backend/tests/`; `.github/workflows/offline-tests.yml` runs 4 offline files. No frontend unit tests (`build` = `tsc && vite build`).
- **Deploy**: `docker-compose.yml` (PostGIS, backend, nginx frontend), `backend/Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`. No cloud/K8s manifests.

## 9. Top 10 Gaps: Real Sentinel-1 -> Map & Report
1. **GeoTIFF/SAFE calibration & CRS reader** (`rasterio` missing; PIL only) — **2–3 d**.
2. **Scene upload UI wired to `POST /scenes/upload`** (+ size/MIME/CRS checks) — **1 d**.
3. **`S1_SOFT_GATE` backend adapter for `ml/cascade/`** — **1.5–2 d**.
4. **Remove silent sample-PNG fallback** (`detection.py:40-42`) — **0.5 d**.
5. **Affine CRS polygon georeferencing** (replace linear bbox mapping in `utils/image.py`) — **1 d**.
6. **Live historical wind/current forcing** (`OPEN_METEO_ENABLED` off; `earthaccess` missing; DEMO guard blocks real v1 drift) — **1.5–2 d**.
7. **UI-driven real AIS ingestion** (MarineCadastre/GFW by scene bbox/time) — **1.5–2 d**.
8. **Durable async jobs for large scenes** (fix hardcoded bbox/`image_source=None`, add UI polling) — **1.5 d**.
9. **Wire v2 report & persist Settings** (`ReportsPage` uses v1 report; `SettingsPage` is local-only) — **1 d**.
10. **DB/deploy hygiene** (3 divergent SQLite DBs; `docker-compose.yml` missing `MARINEX_API_TOKEN`/`.env`; `nginx.conf` needs `client_max_body_size`; `GET /drift/{id}` mutates DB) — **1 d**.
