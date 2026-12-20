# Global pilot discovery

Full tables live outside git, under `C:\Users\veere\marinex_data\pilots\global_pilot_001\discovery\`.

- `candidate_incidents.csv` and `.json` — eight incidents scored 0–100.
- `source_access_matrix.csv` — what can actually be fetched.
- `selection_report.md` — why one incident was kept.

**First selection:** M/V Golden Ray, St. Simons Sound, Georgia, 8 September 2019 (`golden_ray_2019`).  
**Slick attribution:** NO-GO. See `docs/pilots/GLOBAL_PILOT_GO_NO_GO.md`.

Wakashio was the priority name and has published Sentinel-1 slicks, but the only legal AIS in hand is a JTSB excerpt of that one ship on the grounding day. That does not satisfy surrounding-traffic tracks for the August slick, so it fails the hard AIS gate.

Golden Ray is in US waters. The MarineCadastre day file is now on disk and checksummed (`f25f4c046fdb7a9e8ab4f8e9bf676e6139276b967f6e44f795bef0e6682a23c7`). It has 8,313,663 position rows. MMSI 538007762 appears 402 times, all inside the St. Simons box, from 00:01:33 to 12:26:53 UTC. The IMO column on those rows is blank. Thirty-seven MMSIs and 12,589 points fall in the local box, so surrounding traffic is present. The Sentinel-1 GRD for 11:25 UTC that day, hourly ERA5 wind, and daily Copernicus Marine surface currents are downloaded. They are described in `GLOBAL_PILOT_ACQUISITION.md` and `GLOBAL_PILOT_ENVIRONMENTAL_VALIDATION.md`. A second pass of the NOAA IncidentNews CSV did not find a replacement incident that already has a spill polygon. That note is `discovery/second_pass_no_polygon.md` under the pilot data root.

The code that will consume this data is audited in `GLOBAL_PILOT_EXISTING_CODE_AUDIT.md`. The seven-factor weights are unchanged.

This file does not claim the attribution run has executed.
