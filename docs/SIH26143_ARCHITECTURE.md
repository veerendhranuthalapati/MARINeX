# SIH26143 architecture

## Flow

```text
SatelliteObservation → DetectionProvider → SpillCharacterization
        → EnvironmentalDataProvider → DriftSimulation (HINDCAST/FORECAST)
        → AISDataProvider → CandidateDiscovery → RankingEngine → IncidentReport
```

## Backend modules

- `services/detection/` — adapters (MOCK, classical, production ML read-only)
- `services/characterization/` — polygon + pixel mask metrics
- `services/environmental/` — mock, CSV fixture, optional Oscar/Harmony
- `services/drift/` — Lagrangian particle baseline
- `services/ais/` — CSV provider + ingestion validator
- `services/attribution/` — weighted explainable ranking
- `services/pipeline/orchestrator.py` — partial-failure tolerant post-detection chain
- `api/v1/incidents.py`, `drift.py`, `attribution.py`, `pipeline.py`, `demo.py`

## Frontend

Investigation workflow: Dashboard → Detection → Drift → AIS → Candidates → Reports (`frontend/src/pages/*`).

## Persistence

Incidents, slicks, detection runs, evidence ledger (SQLAlchemy). Large rasters via filesystem artifacts (`app/utils/artifacts.py`).