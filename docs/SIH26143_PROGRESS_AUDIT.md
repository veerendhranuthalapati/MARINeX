# SIH26143 progress audit

## 1. Verdict

MARINeX has a substantial interface and a synthetic demonstration pipeline, plus research code for real SAR and historic AIS.
It is not yet demonstrated as a validated, automatic real-scene-to-vessel system.
The biggest gap is a verified real incident joining a reliable georeferenced slick, historical forcing and sufficiently complete AIS with independently established attribution ground truth.
Demo steps below are based on implementation and prior artifacts; the demo was **NOT RUN in this audit**.
This audit did not open the open TEST split or Part III, run inference, or inspect model files.

## 2. Requirement matrix

Status is conservative: `DONE-VERIFIED` requires execution or direct output inspected during this audit, not just source or a previous report. Data tags describe evidence available to the implementation, not guaranteed configured access. Effort is a rough single-developer estimate, excluding data acquisition and validation delays.

| ID | Requirement | Status | Data realness | Evidence | Main limitation | Remaining work | Effort | Risk |
|---|---|---|---|---|---|---|---|---|
| R1 | SAR detection | PARTIAL | SYNTHETIC | `backend/app/services/detection/service.py`, `production_ml.py`, `backend/app/core/config.py`, `docs/RESTART_2026-12_REPORT.md` | Production U-Net is a synthetic benchmark model; B0 real-data validation has poor precision. | Demonstrate reliable real-scene inference and independent validation. | L | high |
| R2 | Optical EO detection | STUB | NONE | `backend/app/services/detection/classical_baseline.py` | Generic thresholding mentions optical; a validated optical-specific inference and training path is UNVERIFIED. | Define and validate Sentinel-2 workflow if needed. | L | high |
| R3 | Geometry | PARTIAL | SYNTHETIC | `backend/app/services/detection/characterizer.py`, `geospatial/georef.py`, `backend/tests/test_geometry.py` (7 tests included in 9-pass subset) | Requires valid geographic transform for physical units; not all research images have one. | Verify actual real-scene geometry and uncertainty. | M | medium |
| R4 | Age estimation | NOT STARTED | NONE | `docs/SIH26143_SCIENTIFIC_LIMITATIONS.md`; `backend/app/services/drift/service.py` | Drift age hypotheses are assumptions, not a measured oil age. | Acquire temporal evidence and validate estimator if feasible. | L | high |
| R5 | Currents, wind, waves | PARTIAL | REAL | `backend/app/services/environmental/service.py`, `external_data/registry.py`, `docs/SIH26143_SCIENTIFIC_LIMITATIONS.md` | Real products require enabled providers, credentials and coverage; real wave forcing and live access UNVERIFIED. | Verify historical products, credentials, units, coverage and provenance. | L | high |
| R6 | Backward drift and uncertainty | PARTIAL | SYNTHETIC | `backend/app/services/drift/service.py`, `backend/tests/test_drift_service.py`, `backend/app/services/attribution/ranking.py` | Ensemble hypotheses are not a validated true origin/time; synthetic forcing cannot support V2 conclusion. | Run against historical forcing and known-event uncertainty. | L | high |
| R7 | Forward forecast | PARTIAL | SYNTHETIC | `backend/app/services/drift/service.py`, `attribution/matcher.py` | Forward check exists; operational forecast coverage and quality UNVERIFIED. | Test real forward scenarios, uncertainty and UI. | L | high |
| R8 | Historical AIS | PARTIAL | REAL | `scripts/ingest_ais.py`, `backend/app/services/ais/`, `docs/pilots/GLOBAL_PILOT_AIS_VALIDATION.md` | Local availability and licence for the desired region are UNVERIFIED; bundled CSV is demo. | Secure usable historical positions, coverage and rights. | L | high |
| R9 | Reconstruct traffic | PARTIAL | REAL | `backend/app/services/ais/track_reconstruction.py`, `docs/pilots/GLOBAL_PILOT_AIS_VALIDATION.md` | Pilot is a reported track reconstruction, not a real spill attribution run. | Check real origin-window coverage, gaps and provenance. | M | high |
| R10 | Filter traffic | PARTIAL | SYNTHETIC | `backend/app/services/ais/csv_provider.py`, `backend/app/services/attribution/matcher.py` | Position/time filtering may miss true vessels if AIS or uncertainty is incomplete. | Measure candidate-generation recall on labelled cases. | L | high |
| R11 | Suspect scoring | PARTIAL | SYNTHETIC | `backend/app/services/attribution/engine.py`, `ranking.py`, `backend/tests/test_attribution_scoring.py` | Rule weights are not calibrated probabilities; dark-vessel attribution and real anomaly accuracy UNVERIFIED. | Validate factors and missing-data behavior with known cases. | L | high |
| R12 | Ranked explanations | PARTIAL | SYNTHETIC | `backend/app/services/attribution/ranking.py`, `backend/app/api/v1/attribution_v2.py` | Explanations and abstention exist; no validated real culprit ranking demonstrated here. | Review real evidence and compare baselines. | L | high |
| R13 | Automated scene-to-ranking | PARTIAL | DEMO | `backend/app/api/v1/demo.py`, `backend/app/api/v1/pipeline.py`, `docs/SIH26143_PIPELINE.md` | Post-detection endpoint takes a pre-existing slick; V2 abstains for synthetic forcing. | Connect real detection, forcing and AIS with provenance and gates. | L | high |
| R14 | Visual interface | PARTIAL | DEMO | `frontend/src/pages/`, `frontend/src/services/api.ts` | Pages and maps are wired; real end-to-end inputs and offline behavior were not tested in this audit. | Run and verify a real case, API error states and usability. | M | medium |
| R15 | Validation and cases | PARTIAL | SYNTHETIC | `backend/tests/`, `docs/VESSEL_ATTRIBUTION_EVALUATION.md`, `experiments/real_s1/b0_real_s1_unet_seed42/B0_STOPPED_BY_USER.md` | Synthetic tests cannot establish real detection or culprit accuracy; independent real case UNVERIFIED. | Validate by acquisition and incident, include negative controls and abstentions. | L | high |
| R16 | Delivery readiness | PARTIAL | DEMO | `README.md`, `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `.github/workflows/offline-tests.yml` | Deployment, recording and full gates NOT RUN; external accounts and dataset licences remain dependencies. | Rehearse setup and demo; record honest fallback; test deployment. | M | medium |

### Technical evidence and limits

* **Detection and geometry.** `backend/app/services/detection/service.py` selects `PRODUCTION_ML`, `CLASSICAL_BASELINE`, or `MOCK`; `backend/app/core/config.py` points the production model at `models/best_model/marinex_unet_v1.pt`. `reports/final_model_benchmark.md` labels its final U-Net results synthetic: precision 0.9080, recall 0.9731. These are **not real spill performance**. The independent B0 research track reports best epoch 18 VAL AP_grid approximately 0.1067 (`experiments/real_s1/b0_real_s1_unet_seed42/B0_STOPPED_BY_USER.md`); at threshold 0.95 VAL precision 0.126 and recall 0.581 (`docs/RESTART_2026-12_REPORT.md`). These are retrospective report values, not newly evaluated metrics. Geometry implements area, perimeter, centroid, length, width, orientation, compactness and fragmentation (`characterizer.py`, `georef.py`); no measurement is valid without the applicable georeference.
* **Drift and forcing.** `backend/app/services/drift/service.py` implements a custom Lagrangian/ensemble approach, not a verified OpenDrift integration. OSCAR overlay requires enabled OSCAR and Harmony plus credentials; `environmental/service.py` otherwise retains its base snapshot. Open-Meteo is optional; ERA5 provider explicitly raises `NotImplementedError` (`environmental/era5_provider.py`). Whether valid historical wind, current and waves are available for a chosen incident is **UNVERIFIED**. Age hypotheses are not an age estimate.
* **External-source status.** `backend/app/services/external_data/registry.py` and `frontend/src/utils/sourceStatus.ts` define statuses, which depend on config and live probes. OSCAR/Harmony show `IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED` when enabled, otherwise `NOT_AVAILABLE_OR_NOT_SUPPORTED`; GIBS reports `FULLY_INTEGRATED_AND_TESTED` only after a successful connectivity probe and otherwise `IMPLEMENTED_BUT_PROVIDER_ACCESS_REQUIRED`. Giovanni, OpenScienceLab and ASF Vertex are `EXTERNAL_RESEARCH_LINK_ONLY`. ASF search/HyP3 integration exists in `external_data/asf_service.py`, `hyp3_service.py`, `api/v1/earthdata.py`; their current account, live access and probe results are **UNVERIFIED**. No network probe was run here.
* **AIS reality.** `csv_provider.py` defaults to `backend/samples/sample_ais_trajectories.csv` and labels it `SAMPLE_DATA`. A prior Golden Ray pilot reports real NOAA MarineCadastre 2019-09-08 AIS: 12,589 regional points and 37 MMSIs, and calls the source US government public domain (`docs/pilots/GLOBAL_PILOT_AIS_VALIDATION.md`). That report says reconstruction did not run drift or rank a vessel. This audit did not inspect the actual AIS archive, independently verify its presence, usage rights, or coverage at the requested region. GFW track access can be restricted (`backend/app/services/attribution/ranking.py`); event records are not a substitute for complete tracks.
* **Ranking.** Legacy `backend/app/services/attribution/engine.py` scores proximity `100 exp(-distance_km/4.8)`, temporal `100 exp(-(minutes/75)^2)`, trajectory and vessel behavior, with configured weights 0.35/0.25/0.25/0.15 (`backend/app/core/config.py`). V2 `ranking.py` uses spatial 0.28, temporal 0.24, drift 0.20, AIS quality 0.10, movement 0.06, SAR/AIS correspondence 0.06, and identity reliability 0.06; it includes abstention for unverified detections, missing georeferencing/time, inadequate tracks, and synthetic forcing. Track gaps/interpolation and available GFW gap/loitering events are handled in `ais/track_reconstruction.py` and `ais/gfw_provider.py`; proof of dark vessels is **UNVERIFIED**. Scores are investigative priorities, not calibrated probabilities or proof of guilt. A real slick plus real AIS end-to-end attribution is **UNVERIFIED**; none was observed during this audit.
* **ML restart.** `B0_OFFICIAL_REPORT.md` still says RUNNING and PENDING; this stale document conflicts with the later `B0_STOPPED_BY_USER.md`, which records a user stop and best epoch 18. `reports/restart_plan_2026-12/STATUS.md` records a later S0 start and epoch-2 check; `S0_train.log` ends in a thermal pause. No trainer Python process was found at audit start, despite stale last-log state. S0 completion is **UNVERIFIED** (saved validation files through epoch 7 were listed); S1 completion **UNVERIFIED** (no restart-S1 directory was found). An older `overnight_summary.json` says BLOCKED for an earlier attempt and does not establish the later run's outcome.

## 3. Completion estimate

Subjective engineering progress, not a claim of scientific or deployment readiness:

| Group | Weight | Fraction | Contribution | Rationale |
|---|---:|---:|---:|---|
| R1–R4 detection/characterisation | 25% | 0.35 | 8.75% | Synthetic model and geometry exist; real precision and optical remain major gaps. |
| R5–R7 drift | 20% | 0.35 | 7.00% | Custom drift and forcing adapters exist; historic forcing and real-case validation unverified. |
| R8–R12 AIS/attribution | 30% | 0.35 | 10.50% | Real AIS pilot and scoring code; no verified real end-to-end attribution. |
| R13 pipeline | 5% | 0.20 | 1.00% | Demo and post-detection orchestration exist; real complete chain is unverified. |
| R14 interface | 10% | 0.65 | 6.50% | Many implemented views and API wiring; operational workflows need verification. |
| R15–R16 validation/delivery | 10% | 0.30 | 3.00% | Tests and delivery files exist; operational validation and deployment remain. |

**Weighted judgement: 36.75%**. This is a planning estimate, not an empirical measurement. Strictly counting requirements both `DONE-VERIFIED` and `REAL` in the matrix gives **0/16 (0%)**; this reflects the narrow audit evidence bar, not absence of useful real-data work.

## 4. Demo-readiness

Proposed five-minute walkthrough, **NOT RUN in this audit**: (1) open Overview and show context imagery (REAL imagery context, not a SAR observation); (2) use the labelled demonstration pipeline (`DEMO`, `backend/app/api/v1/demo.py`); (3) show synthetic slick geometry and simulated hindcast (`SYNTHETIC/DEMO`); (4) show sample AIS tracks and explain candidate ranking/abstention (`DEMO`); (5) open evidence/report with provenance (`DEMO`). What can break: backend or credentials unavailable, external map/catalogue connectivity, missing local database fixtures, or an attribution correctly abstaining. Do not present the demonstration as a verified spill-to-culprit result.

## 5. Gaps ranked by judging impact

1. Real, independently documented incident joining verified slick, forcing and AIS — `backend/app/services/spill_event/`, `attribution/investigation_service.py` (L; external data).
2. Real SAR false positives and acquisition independence — `ml/data/real/`, `ml/evaluation/`, `experiments/forensics/` (L).
3. Real end-to-end orchestration and abstention — `backend/app/services/pipeline/orchestrator.py`, `api/v1/attribution_v2.py` (L).
4. Historical AIS coverage and licence — `scripts/ingest_ais.py`, `backend/app/services/ais/` (L; external access).
5. Historical winds/currents and uncertainty validation — `backend/app/services/environmental/`, `drift/service.py` (L; credentials).
6. Objective scoring against incident baselines and negatives — `ml/evaluation/attribution_eval.py`, `docs/VESSEL_ATTRIBUTION_EVALUATION.md` (L).
7. Georeferenced image ingestion and mask/polygon provenance — `backend/app/services/geospatial/georef.py`, `api/v1/scenes.py` (M–L).
8. EO decision and optional age evidence — `backend/app/services/detection/`, `drift/service.py` (L; external imagery).
9. Explain real versus synthetic at every UI step — `frontend/src/pages/`, `frontend/src/services/api.ts` (M).
10. Reproducible demo/deployment and recorded fallback — `scripts/start_marinex_dev.ps1`, `README.md`, `docker-compose.yml` (M).

## 6. Plans

* **Days 1–3:** (1) inventory the real incident, AIS rights, forcing and credentials (M; external); (2) rehearse and label the demo without claiming real attribution (M); (3) verify georeference, UTC and source lineage on one real scene (M); (4) run V2 gates and document missing inputs (M); (5) present existing VAL results and remaining limitations (S). Do not tune on locked data.
* **Days 4–7:** assemble real historical AIS and wind/current coverage (L; external); independently verify slick and acquisition (L; external); test track reconstruction, drift and abstentions on that case (L); build a transparent manual-to-automated case walkthrough (M).
* **Days 8–14:** expand to independent acquisitions and labelled incidents, including no-vessel controls (L; external); assess candidate recall, false attribution, precision/recall and uncertainty (L); improve failure modes on TRAIN/VAL only (L); run deployment and demo rehearsal (M). An untouched locked evaluation requires a separate agreed protocol, only after selection is frozen.

## 7. Risks and honesty notes

Synthetic benchmark numbers are not real-world accuracy; the B0 VAL result indicates many false positives and is not a held-out test score. Acquisition identity and channel semantics still need verification for untraced sources. AIS gaps do not establish absence; ranking is not liability. Historic winds/currents and their timestamps must be verified. Context satellite imagery is not SAR detection. Distinguish demo records, real observations, simulated trajectories and unverified detections. External source licences and service terms require review; do not imply that access to one region establishes coverage elsewhere.

## 8. Questions for the user

1. What is the submission or demonstration deadline?
2. Do you have access to historic AIS tracks for the target region and time, with permission to use them?
3. Do you have a real incident with an independently verified slick and known acquisition time/location?
4. Are Earthdata and historical wind/current data credentials available?
5. Is optical detection essential for the submission, or is SAR the priority?
6. After training and selection are frozen, should a separately approved one-shot locked evaluation be planned?

## 9. Commands run and inventory appendix

* `Get-CimInstance Win32_Process` filtered to Python — two processes belonging to the already-running local Uvicorn backend; no trainer seen. Did not stop or start either.
* `Get-Content .../STATUS.md -Tail 45` and `BLOCKED.md` if present — later S0 epoch-2 check recorded; no BLOCKED file observed. `Get-Content .../S0_train.log -Tail 18` — last log was a thermal pause; no current trainer process observed.
* `Get-ChildItem`, `rg --files`, `rg` and `Get-Content` on route, frontend, documentation, configuration names, reports and source files — inventories and evidence above. No `.env` values printed. No archive, split or checkpoint opened.
* `.venv312/Scripts/python.exe -m pytest backend/tests --collect-only -q` — 105 tests collected, 1 warning; no tests executed by this command.
* `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 .venv312/Scripts/python.exe -m pytest backend/tests/test_geometry.py backend/tests/test_attribution_scoring.py backend/tests/test_drift_service.py -q -p no:cacheprovider` — 9 passed, 1 warning, 0.42 s reported. These are small CPU tests, not real-data validation.
* Frontend build, full backend/ML tests, actual pipeline, and live source probes: **NOT RUN** in this audit. The earlier frontend build is not treated as an audit run. A per-command external timeout was not configured; the checks reported above completed in seconds.

Inventory: root has `backend`, `frontend`, `ml`, `configs`, `scripts`, `docs`, `experiments`, `reports`, `data`, and `models`; `backend/app` contains `api`, `core`, `models`, `repositories`, `schemas`, `services`, `utils`; `ml` contains data, models, training, evaluation, inference, calibration, AIS, explainability, tests and related modules; configs include cases, data, datasets, environments, pilots and training. See `scripts/` and `frontend/src/pages/` for the full names. `backend/requirements.txt`, `backend/requirements-earthdata.txt`, `ml/requirements.txt`, both Dockerfiles, compose, and `.github/workflows/offline-tests.yml` exist; recorded demo or presentation material: **UNVERIFIED**. Grep matching-line counts (not issue counts): backend route area 102, backend services 100, frontend pages 85, ML 32 for demo/mock/fixture/placeholder/TODO/NotImplemented; `detection/service.py` and `environmental/era5_provider.py` are representative. `.env.example` and `frontend/.env.example` were inspected for names only; no live secret values were read or printed.

### Frontend page and API inventory

All operational data calls use `frontend/src/services/api.ts`; absent backend, page shells may render but data/actions are unverified or error/empty, not a working operational workflow. The model page also references a separate local status service at port 8765 (`ModelIntelligencePage.tsx`). Data realness is conditional on backend records; the bundled runnable flow is demo-labelled.

| View | API methods (from `frontend/src/pages/`) | Offline / realness |
|---|---|---|
| Overview | `checkHealth`, `getScenes`, `getSlicks`, `getIncidents`, `getInvestigations`, `getVessels`, `getDriftSimulation`, `getIncidentEvidence` | Shell may render; stored real/demo, API needed for current data. |
| Investigations | `getIncidents`, `getInvestigations`; detail additionally scene/slick/AIS/drift/environment/candidates | Real/demo/empty conditional; live data unavailable offline. |
| Detection | `getScenes`, `getIncidents`, `getIncidentDetail`, `runDetection` | Model or demo depending choice; no detection offline. |
| Satellite Discovery | `checkHealth`, `asfSearch`, `asfQueueDownload`, `asfVertexUrl` | Real catalogue when provider available; search/download unavailable offline. |
| Research & Sources | `getEarthdataSources`, `getResearchLinks`, `getEarthdataAuthStatus` | Config/probe metadata; unavailable offline. |
| Drift Analysis | `getSlicks`, `runDriftHindcast` | Legacy simulation is demo-limited; API required. |
| AIS Intelligence | `getVessels`, `getVesselTrajectory` | Provider dependent, bundled CSV demo; API required. |
| Vessel Attribution | `getInvestigations`, `getCandidates`, `getLatestAttributionV2`, `runAttributionV2` | Conditional real data or demo; V2 can abstain; API required. |
| Evidence Ledger | `getIncidents`, `getIncidentDetail`, `runDemoCase` | Stored real/demo or empty; API required. |
| Reports | `getInvestigations`, `generateReport` | Data/provenance dependent; API required. |
| Model Intelligence | `getMlCard`, `getMlValidation`, `getRealS1Track`; separate local status fetch | Reported model metadata; services required for live details. |
| Explainability | `getExplainabilityValidation` | Validation metadata, not proof of real detection; API required. |
| Settings | `checkHealth` | Local shell may render; API health requires backend. |

### Route inventory

Routes below are source-derived, not individually exercised. Common prefix `/api/v1`; `backend/app/main.py` also mounts the router at `/api`. Each classification applies to all listed methods unless qualified. `stored` means database/repository data can be real, demo, or empty; `external` means live provider/credentials required; `experimental` means research inference is not validated production. Endpoint names alone do not prove results are real.

* **ais** (`backend/app/api/v1/ais.py`; configured AIS provider; sample or external): `POST /ais/query`, `GET /ais/trajectories/{vessel_id}`, `GET /ais/corridor/all`, `GET /ais/positions`, `GET /ais/coverage`, `GET /ais/gfw/events`, `GET /ais/vessels/{identifier}/identity`.

* **attribution** (`backend/app/api/v1/attribution.py`; demo-restricted legacy scores / stored results): `POST /attribution/{slick_id}/run`, `GET /candidates/{slick_id}`.

* **attribution_v2** (`backend/app/api/v1/attribution_v2.py`; computed conditional on real inputs, otherwise abstains; stored runs): `GET /events/{event_id}`, `POST /events/{event_id}/review`, `POST /attribution/v2/{slick_id}/run`, `GET /attribution/v2/runs/{run_id}`, `GET /attribution/v2/{slick_id}/latest`, `POST /attribution/v2/batch`.

* **cantarell_v3_inference** (`backend/app/api/v1/cantarell_v3_inference.py`; experimental inference): `GET /ml/cantarell-v3/experimental/info`, `POST /ml/cantarell-v3/experimental/infer`.

* **demo** (`backend/app/api/v1/demo.py`; DEMO fixtures and synthetic chain): `POST /demo/seed`, `POST /demo/run-e2e`, `POST /demo/cases/{case_id}`.

* **detection** (`backend/app/api/v1/detection.py`; computed detector or mock by request; input-dependent): `POST /detection/run/{scene_id}`, `GET /detection/run/{scene_id}/details`.

* **drift** (`backend/app/api/v1/drift.py`; demo-restricted legacy simulation): `POST /drift/{slick_id}/simulate`, `GET /drift/{slick_id}`.

* **earthdata** (`backend/app/api/v1/earthdata.py`; external services, source metadata, or stored queue; endpoint-dependent): `GET /earthdata/sources`, `GET /earthdata/auth/status`, `POST /earthdata/asf/search`, `GET /earthdata/asf/vertex-url`, `POST /earthdata/asf/downloads`, `GET /earthdata/asf/downloads`, `POST /earthdata/asf/downloads/{entry_id}/run`, `GET /earthdata/hyp3/status`, `POST /earthdata/hyp3/jobs/rtc`, `GET /earthdata/hyp3/jobs`, `POST /earthdata/oscar/point`, `POST /earthdata/harmony/oscar/subset`, `GET /earthdata/gibs/layers`, `GET /earthdata/gibs/tiles/{layer}/{time}/{z}/{x}/{y}.jpg`, `GET /earthdata/compatibility/hyp3`, `GET /earthdata/research/links`, `POST /earthdata/provenance`.

* **environment** (`backend/app/api/v1/environment.py`; demo-restricted legacy forcing): `GET /environment/{slick_id}`.

* **evidence** (`backend/app/api/v1/evidence.py`; stored): `GET /evidence/{incident_id}`.

* **explainability** (`backend/app/api/v1/explainability.py`; computed/validation metadata; input-dependent): `POST /explainability/run`, `GET /explainability/validation`.

* **health** (`backend/app/api/v1/health.py`; health response): `GET /health`.

* **incidents** (`backend/app/api/v1/incidents.py`; stored and detection; some outputs demo-labelled): `POST /incidents`, `GET /incidents`, `GET /incidents/{incident_id}`, `PATCH /incidents/{incident_id}`, `POST /incidents/{incident_id}/scenes`, `POST /incidents/{incident_id}/detect`, `GET /incidents/{incident_id}/evidence`, `POST /incidents/{incident_id}/evidence`, `GET /incidents/{incident_id}/detection-runs`, `GET /incidents/{incident_id}/drift-reports`, `GET /incidents/{incident_id}/attribution`, `GET /incidents/{incident_id}/origin`, `GET /incidents/{incident_id}/report`.

* **investigations** (`backend/app/api/v1/investigations.py`; stored): `GET /investigations`, `GET /investigations/{slick_id}`, `PATCH /investigations/{slick_id}`.

* **jobs** (`backend/app/api/v1/jobs.py`; stored jobs; handler-dependent): `POST /jobs`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/run`, `GET /jobs`.

* **ml** (`backend/app/api/v1/ml.py`; metadata/reports): `GET /ml/card`, `GET /ml/validation`, `GET /ml/real-s1-track`, `GET /ml/sos-vv-track`.

* **pipeline** (`backend/app/api/v1/pipeline.py`; post-detection orchestration; synthetic fallback optional): `POST /pipeline/incidents/{incident_id}/slicks/{slick_id}/run`, `GET /pipeline/health`.

* **reports** (`backend/app/api/v1/reports.py`; stored or generated; legacy generation demo-restricted): `POST /reports/{slick_id}/generate`, `GET /reports/{slick_id}`, `GET /reports/{slick_id}/markdown`.

* **scenes** (`backend/app/api/v1/scenes.py`; stored; upload accepts user input): `GET /scenes`, `GET /scenes/{scene_id}`, `POST /scenes/upload`.

* **slicks** (`backend/app/api/v1/slicks.py`; stored): `GET /slicks`, `GET /slicks/{slick_id}`, `GET /slicks/{slick_id}/geojson`.

* **sos_vv_inference** (`backend/app/api/v1/sos_vv_inference.py`; experimental inference): `GET /ml/sos-vv/experimental/info`, `POST /ml/sos-vv/experimental/infer`.

* **vessels** (`backend/app/api/v1/vessels.py`; configured AIS provider): `GET /vessels/{vessel_id}`.

* **root** (`backend/app/main.py`): `GET /` — static service metadata.

Route inventory was generated by a read-only Python AST scan of route definitions and appended only to this audit file. The pytest collection command used its default cache settings, so incidental pytest cache changes cannot be ruled out; no existing project source, configuration, or documentation file was intentionally edited during this audit.
