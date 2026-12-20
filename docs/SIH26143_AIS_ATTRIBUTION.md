# SIH26143 AIS and attribution

## AIS ingestion

- `scripts/ingest_ais.py` — validates MMSI, coordinates, timestamps; writes optional normalized CSV + JSON report
- Runtime provider: `CSVAISProvider` (`backend/samples/sample_ais_trajectories.csv` for demo)

## Track reconstruction

Grouped by MMSI, sorted UTC; segment metrics in attribution engine.

## Ranking (`VesselAttributionEngine`)

Weighted components (default): proximity 0.35, temporal 0.25, trajectory 0.25, behavior 0.15.  
Scores 0–100 per component; `overall_score` is investigative compatibility, not liability probability.

## Human review

Contract field `human_review_status` on `VesselCandidateContract` (API extension path via incident/evidence workflows).