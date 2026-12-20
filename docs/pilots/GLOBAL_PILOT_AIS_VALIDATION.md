# Golden Ray AIS validation

Incident: M/V Golden Ray, St. Simons Sound, 8 September 2019.  
Provider used by V2: `ParquetAISProvider` with source id `noaa_marinecadastre_2019_09_08`.  
The sample CSV was not queried.

## Source

| Item | Value |
|---|---|
| Dataset | NOAA MarineCadastre `AIS_2019_09_08` |
| URL | https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2019/AIS_2019_09_08.zip |
| License | US government public domain |
| Bytes | 321,030,997 |
| SHA-256 | `f25f4c046fdb7a9e8ab4f8e9bf676e6139276b967f6e44f795bef0e6682a23c7` |
| Rows in the national file | 8,313,663 |

The national file remains in `raw/ais`. Rows outside the St. Simons box were counted and left in that zip. They were not deleted.

## Regional Parquet

Box: longitude −81.7 to −81.1, latitude 30.9 to 31.4.

| Check | Result |
|---|---|
| Rows kept | 12,589 |
| Unique MMSIs | 37 |
| In-box rows rejected | 0 |
| Unparsed coordinates in the national file | 0 |
| Blank IMO among kept rows | 12,589 |
| COG stored as null because the value was unavailable | 1,202 |
| Heading stored as null because the value was 511 | 8,313 |
| Parquet SHA-256 | `69c8541422c5c2bf9ee207a9134da487cf075fd326b6e47fba8af79d1c695b64` |

`ParquetAISProvider` returned the same 12,589 observations and 37 vessels. Timestamps stayed on 8 September 2019 UTC.

## Target vessel

| Field | Result |
|---|---|
| MMSI | 538007762 |
| Points | 402, all inside the box |
| First / last | 2019-09-08T00:01:33Z to 2019-09-08T12:26:53Z |
| IMO inside the position messages | blank |
| Name and call sign inside the position messages | blank |
| Resolved vessel id | `vessel_538007762` |
| Resolved display name | `MMSI 538007762` |
| Identity confidence | 0.55 |
| Identity conflicts | none |

IMO 9775816 comes from the USCG hearing exhibit recorded in the discovery selection report. It was not written into the observations and was not passed to `resolve_vessel_identities`. Vessel name alone was not used to merge this MMSI with any other ship.

## Track reconstruction

`VesselTrackService` ran with the existing thresholds. For MMSI 538007762:

- 402 raw points, 402 usable, 0 flagged
- 1 segment
- no interpolated points
- longest gap 362 seconds

The audit file is `interim/ais/golden_ray_track_audit.csv`. It has a header only, because nothing was interpolated or rejected.

This does not rank the vessel and does not run drift.
