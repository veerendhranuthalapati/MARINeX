# MARINeX — Vessel Attribution Architecture

## 1. Overview

MARINeX separates upstream Sentinel-1 oil-spill detection from downstream **georeferenced event extraction, historical AIS track reconstruction, multi-hypothesis Lagrangian drift modeling, 7-component candidate attribution, and abstention governance**. The frozen segmentation artifacts (`models/best_model/marinex_unet_v1.pt`, `data/manifests/REAL_S1_V2.csv`, `data/splits/real_s1_v2_split.json`) remain completely untouched.

## 2. End-to-End Data Flow

```text
Sentinel-1 Acquisition / GeoTIFF + UTC Timestamp
  └─▶ Geospatial & SpillEvent Service (EPSG:4326 transform, pixel geometry preserved,
      event_validation_tier gating, multi-age hypotheses)
        ├─▶ Environmental Forcing Service (NetCDF / CSV / Open-Meteo / NASA OSCAR)
        │     └─▶ LagrangianEnsembleDriftEngine (multi-age hindcast + forward overlap)
        ├─▶ CompositeAISProvider (Parquet/DuckDB + CSV + Global Fishing Watch v3)
        │     ├─▶ VesselIdentityService (IMO anchor, MMSI reuse/conflict detection)
        │     └─▶ VesselTrackService (UTC sort, flagging, segmentation, bounded interp)
        └─▶ SarVesselService (optional GFW 4Wings sar-vessel-detections-v3 matching)
              └─▶ CandidateGeneration + VesselMatching + VesselRankingService
                    └─▶ AttributionRunContract + Evidence Ledger + Forensic Report + UI
```

## 3. Persistent Storage & Contracts

- **Contracts (`backend/app/schemas/attribution_contracts.py`):**
  - `SpillEventContract`, `SatelliteAcquisitionMeta`, `SpillGeometryMeta`, `DetectionUncertainty`, `SpillAgeHypothesis`
  - `AISObservationContract`, `VesselIdentityContract`, `TrackSegmentContract`, `ReconstructedPointContract`
  - `CandidateAttributionContract`, `SevenFactorBreakdown`, `AttributionRunContract`, `AbstentionReason`
- **Database Models (`backend/app/models/`):**
  - `spill_events`, `vessels`, `vessel_identities`, `ais_points`, `vessel_track_segments`, `environmental_observations`, `environmental_snapshots`, `drift_simulations`, `vessel_candidates`, `attribution_runs`, `evidence_records`
  - Migrations wired via Alembic (`backend/alembic.ini`, `backend/migrations/`).

## 4. Backend Service & API Modules

- **Geospatial & Event:** `backend/app/services/geospatial/georef.py`, `backend/app/services/spill_event/service.py`
- **AIS & Identity:** `backend/app/services/ais/{provider,csv_provider,parquet_provider,gfw_provider,composite_provider,ingestion,identity,track_reconstruction}.py`
- **Environment & Drift:** `backend/app/services/environmental/{service,netcdf_provider,open_meteo_provider,csv_fixture_provider,oscar_provider,era5_provider}.py`, `backend/app/services/drift/service.py`
- **Attribution & SAR Match:** `backend/app/services/attribution/{candidate_generator,matcher,ranking,sar_vessel_service,investigation_service,engine}.py`
- **API Endpoints (`backend/app/api/v1/`):**
  - `POST /api/v1/attribution/v2/{slick_id}/run`, `GET /api/v1/attribution/v2/runs/{run_id}`, `POST /api/v1/attribution/v2/batch`
  - `GET /api/v1/events/{event_id}`, `POST /api/v1/events/{event_id}/review`
  - `GET /api/v1/ais/positions`, `GET /api/v1/ais/coverage`, `GET /api/v1/ais/gfw/events`, `GET /api/v1/ais/vessels/{identifier}/identity`

## 5. Frontend Investigation Workspace (`frontend/src/`)

- `MapLibreMap.tsx`: distinct observed vs interpolated AIS point layers with UTC timestamp popups, dynamic coordinate badge, slick/origin/drift layers.
- `CandidatesPage.tsx`: V2 multi-hypothesis runner, explicit abstention/coverage governance banner, and side-by-side multi-vessel comparison table.
- `EvidenceDrawer.tsx`: separated supporting, contradictory, and missing evidence + 7-factor breakdown.
- `DriftPage.tsx`: integrated map + live simulation telemetry + `TimelineScrubber`.
- `ReportsPage.tsx`: printable dossier with `?invId=` and `?incident=` support.
