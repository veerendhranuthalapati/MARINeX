# Global pilot — existing V2 code audit

**Branch:** `real-s1-training-local`  
**HEAD:** `2c8969f`  
**Date:** 2026-12-13  
**Rule:** Reuse these services. Do not add a second attribution engine. Do not change the seven-factor weights or track thresholds.

Credential presence was checked as configured / not configured only. Values were not printed.

| Secret | Configured |
|---|---|
| `GFW_API_TOKEN` | yes |
| `EARTHDATA_USERNAME` + `EARTHDATA_PASSWORD` | yes |
| `EARTHDATA_TOKEN` | no |
| `CDS_API_KEY` | no |
| Copernicus Marine username | no |

## Capability matrix

| Capability | Module | Status | Notes |
|---|---|---|---|
| AIS provider interface | `backend/app/services/ais/provider.py` | Implemented and tested indirectly | `query_vessels`, trajectories, `get_positions` → `AISObservationContract` |
| CSV fixture provider | `csv_provider.py` | Implemented and tested | Sample trajectories. Must never be labeled as the pilot source |
| Parquet / DuckDB provider | `parquet_provider.py` | Implemented, not tested on a real archive | Expects a view/table `ais` with `mmsi`, `imo`, `vessel_name`, `vessel_type`, `flag`, `longitude`, `latitude`, `timestamp`, `speed_knots`. Activated only when `PARQUET_AIS_DIR` contains `*.parquet` |
| GFW provider | `gfw_provider.py` | Implemented and tested for 403 tracks | Identity, events, SAR presence. Track download previously 403. Do not retry a denied track endpoint |
| Composite provider | `composite_provider.py` | Implemented | Primary local tracks first; GFW fills only vessels the primary does not already have. If primary returns any trajectories, GFW tracks are not merged into that window |
| CSV ingest | `ingestion.py`, `scripts/ingest_ais.py` | Implemented and tested | Validates MMSI, coordinates, timestamps. Does not invent missing IMO or names |
| Identity resolution | `identity.py` `resolve_vessel_identities` | Implemented and tested | IMO anchors identity. Multiple IMOs on one MMSI stay separate. Name-only merge is forbidden |
| Track reconstruction | `track_reconstruction.py` `VesselTrackService` | Implemented and tested | UTC sort, flags, 60 min segment gap, interpolation only for gaps of 10–30 min. Thresholds must stay as implemented |
| Georeferencing | `geospatial/georef.py` | Implemented and tested | GeoTIFF affine → WGS84 polygons. Ungcoreferenced rasters fail closed |
| Spill event | `spill_event/service.py` | Implemented | Builds `SpillEventContract`, default ages `[1.5, 4.0, 8.0, 12.0]`, search window from acquisition time |
| Environmental interface | `environmental/provider.py` | Implemented | `get_conditions(lat, lon, timestamp)` |
| NetCDF reader | `netcdf_provider.py` | Implemented, not tested on ERA5/CMEMS files | Looks for wind `u10`/`wind_u`/`u_wind` and current `uo`/`u`/`current_u`. **If one pair is absent it substitutes 0.0.** A pilot run must not call this with a one-variable file, or the zero vector will look like calm forcing |
| Open-Meteo historical | `open_meteo_provider.py` | Implemented, gated off | Hourly archive wind plus marine current. Raises if `OPEN_METEO_ENABLED` is false. License recorded as CC BY 4.0 |
| ERA5 CDS provider | `era5_provider.py` | Blocked | No `CDS_API_KEY` |
| OSCAR | `oscar_provider.py` | Partially implemented | Needs `NASA_OSCAR_ENABLED`. Not turned on for this pilot |
| CSV / mock environment | `csv_fixture_provider.py`, `mock_provider.py` | Implemented for tests | Synthetic. Must stay labeled as fixtures |
| Drift ensemble | `drift/service.py` `LagrangianEnsembleDriftEngine` | Implemented and tested on synthetic forcing | Does not change coefficients for a known vessel |
| Candidate generation | `candidate_generator.py` | Implemented | Corridor intersection, not “nearest ship at acquisition” |
| Matching | `matcher.py` | Implemented | Used by the investigation service |
| Seven-factor ranking | `ranking.py` | Implemented and tested | Weights 0.28 / 0.24 / 0.20 / 0.10 / 0.06 / 0.06 / 0.06. Abstains on unverified events, missing georef/time, no AIS, low scores, and near-ties |
| Investigation orchestration | `investigation_service.py` | Implemented and tested on fixtures | `build_default_ais_provider()` falls back to the sample CSV when no parquet archive exists. A real run must set `PARQUET_AIS_DIR` and must record provider id so that fallback cannot be mistaken for MarineCadastre data |
| V2 API | `api/v1/attribution_v2.py` | Implemented and tested | `POST /api/v1/attribution/v2/{slick_id}/run` |
| Persistence | models + Alembic revision `7fdce9d301d8` | Implemented | Spill events, attribution runs, vessels, track segments |
| Frontend investigation views | map, candidates, drift, evidence, reports | Implemented, not exercised on a real incident | Observed vs interpolated AIS layers exist in `MapLibreMap.tsx` |

## What the V2 run expects

- **AIS:** UTC timestamps, WGS84 latitude/longitude, integer MMSI. IMO, name, heading, and nav status may be null.
- **Spill:** WGS84 polygon, acquisition UTC, CRS, validation tier. Unverified model masks abstain unless review overrides that tier.
- **Environment:** time-aligned wind and surface current at the drift locations. Missing coverage must stay missing.
- **Ranking output:** `AttributionRunContract` with per-factor scores, evidence buckets, and an `AbstentionReason` when gates fire.
- **Scores:** investigative compatibility, not probability of legal responsibility.

## Not modified by this audit

Frozen REAL_S1_V2 manifest and split, segmentation checkpoints, historical experiment artifacts, `.env`, and the seven-factor weights.
