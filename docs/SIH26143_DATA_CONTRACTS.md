# SIH26143 data contracts (v1.0.0)

Canonical Pydantic models: `backend/app/schemas/sih26143_contracts.py`.

## SatelliteObservation

| Field | Type | Nullable | Notes |
|-------|------|----------|-------|
| observation_id | string | no | Stable UUID/slug |
| source | string | no | e.g. Sentinel-1, DEMO_SYNTHETIC |
| sensor | string | no | |
| acquisition_time_utc | datetime | yes | UTC only |
| georeferencing_status | enum | no | `GEOLOCATED`, `NON_GEOLOCATED`, `AFFINE_WITHOUT_CRS` |
| pixel_spacing_m | float | yes | Required for m² from pixels |
| polarization_channels | string[] | no | REAL_S1: VV,VH when known |

REAL_S1 NPZ cache entries default to **NON_GEOLOCATED** unless external metadata is attached.

## SpillDetection

Model outputs are **not** calibrated pollution probabilities without validation evidence (`calibration_note`).

## SpillCharacterization

- Pixel metrics always allowed.
- `physical_area_m2`, `perimeter_m` only when georeferencing + pixel scale support them.
- `age_estimate_hours` null unless multi-temporal evidence exists.

## EnvironmentalObservation

Internal vectors: **east/north m/s**, timestamps **UTC**. Quality: `AVAILABLE`, `PARTIAL`, `MISSING`, `OUT_OF_COVERAGE`, `INVALID`.

## VesselCandidate

`final_score` = investigative compatibility (0–100).  
`human_review_status`: `UNREVIEWED` … `DISMISSED`.  
Never emit legally conclusive liability language.

## Versioning

Bump `CONTRACT_VERSION` on breaking changes; API responses may include `contract_version`.