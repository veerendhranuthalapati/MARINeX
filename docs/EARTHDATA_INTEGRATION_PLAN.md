# NASA Earthdata integration — Phase 0 audit summary

## What already exists

- FastAPI v1 router pattern (`backend/app/api/v1/router.py`).
- SAR production inference: VV/VH/DIFF percentile normalization (`ml/data/transforms.py`, frozen U-Net).
- Drift: `MockDriftService` with separate wind + current components (`backend/app/services/drift/service.py`).
- Environmental: `EnvironmentalService` reads sample JSON / demo fallback (not wired to provider registry on drift path).
- Provider ABC: `EnvironmentalProvider` + `EnvironmentalProviderRegistry` (ERA5 stub only).
- Evidence ledger: `EvidenceService` stage records with provenance.
- Jobs: in-process `AsyncJob` threads.
- ML data root: `MARINEX_DATA_ROOT` via `ml/data/real/storage.py`.
- Frontend: MapLibre, `/detection`, `/intelligence/drift`, evidence pages.

## Reuse

- MapLibre map, incident/evidence APIs, drift simulate endpoint, scene upload path.
- `MARINEX_DATA_ROOT` for `data/external/*` storage.
- `EnvironmentalProvider` interface for OSCAR currents (wind unchanged).

## Implement (this change)

| Component | Status |
|-----------|--------|
| ASF `asf_search` catalogue API | Programmatic search + Vertex URL helper |
| ASF download queue (metadata index) | User-selected granules; Earthdata auth for download |
| HyP3 SDK wrapper | Auth detection + job API when `ASF_HYP3_ENABLED` |
| OSCAR via Harmony-Py | Subset + NetCDF read; **requires Earthdata auth** |
| Harmony service | Reusable subset requests |
| GIBS WMS tile proxy | MapLibre-compatible raster tiles (public WMS) |
| Giovanni / OpenScienceLab | Research page — external links only |
| External source registry + health | `/api/v1/earthdata/sources` |
| Provenance → evidence | Optional `incident_id` on import endpoints |
| Satellite Data Discovery UI | Map AOI + ASF results |
| HyP3 panel on Detection | Optional cloud processing |
| OSCAR panel on Drift | Environmental data source display |
| GIBS layer toggle on map | Optional contextual imagery |

## Earthdata authentication required

- ASF granule **download**, HyP3 jobs, Harmony/PO.DAAC **OSCAR** subsets.
- Configure: `EARTHDATA_USERNAME` + `EARTHDATA_PASSWORD` and/or `EARTHDATA_TOKEN` in backend `.env` (see `docs/EARTHDATA_SETUP.md`).

## Do not change

- U-Net weights, training scripts, REAL_S1 manifests, synthetic frozen benchmark artifacts.
- HyP3 products are **not** auto-fed to production ML; see `GET /earthdata/compatibility/hyp3`.

## Optional external only

- ASF Vertex (UI), Giovanni, OpenScienceLab.
