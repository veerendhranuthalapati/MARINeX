# MarineCadastre AIS (MARINECADASTRE_AIS_V1)

## Acquisition
The AccessAIS ordering service was UNAVAILABLE (verified 2026-09). NOAA publishes
open daily point data two ways; we use the official GitHub mirror:

- GeoParquet (2024/2025), GitHub `ocm-marinecadastre/ais-vessel-traffic`
  base URL: `https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-2024-MM-DD.parquet`
- Bulk downloads: `https://marinecadastre.gov/ais/` and
  `https://hub.marinecadastre.gov/pages/vesseltraffic`

Format facts (official readme):
- GeoParquet 1.0.0, Snappy; geometry = WKB Point; EPSG:4326; times UTC;
  downsampled to nearest whole minute; max ~325 MB/day.
- Data dictionary: `https://coast.noaa.gov/data/marinecadastre/ais/data-dictionary.pdf`
- FAQ: `https://coast.noaa.gov/data/marinecadastre/ais/faq.pdf`

## Chosen slice
`ais-2024-12-25.parquet` (~177.9 MB — smallest measured day). Verified sizes:
2024-01-01 227.2 MB, 2024-06-01 282.2 MB, 2024-07-04 303.7 MB, 2024-12-25 177.8 MB.

## Target normalized schema (plan)
MMSI, timestamp(UTC), lat, lon, SOG, COG, heading, vessel type, IMO, callsign,
ship name, navigation status. Fields unavailable in a source record -> null,
never invented. Provenance columns preserved.

## Pipeline (planned next implementation)
1. `download` official day into `raw/ais/` (resumable, record size + sha256).
2. `validate`: MMSI format, coordinate/range checks, timestamp ordering, SOG/COG
   ranges, duplicate rows; every rejected row is counted (never silently dropped).
3. `normalize` to the schema above.
4. `partition` into `processed/ais/partitions/` (year/month(+region) via DuckDB).
5. `benchmark` DuckDB: ingestion speed, scan size, spatial + time filtering.
6. `incident query contract`: (incident_id, origin_probability_polygon,
   start_time, end_time, lookahead) -> candidate vessel tracks (MMSI, track
   points, first/last ts, distance to origin, spatio-temporal consistency).
   Produces an evidence feed for the rule-based attribution layer, and NEVER
   states a vessel caused a spill.

NOT YET MEASURED: row counts, schema, validation stats until the day file is
downloaded and inspected (the file is NOT on the dev host — see final report).