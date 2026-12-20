# Golden Ray slick-attribution go/no-go

**Decision: NO-GO.**  
Date: 2026-12-13.  
Incident: M/V Golden Ray, St. Simons Sound, 8 September 2019.  
Evidence: `C:\Users\veere\marinex_data\pilots\global_pilot_001\validation\geometry_validation.json`

## What was reviewed

The Sentinel-1 product `S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A` is on disk. Its VV channel was inspected around the sound. The file `geometry_validation.json` records the result: status `UNAVAILABLE`, no polygon.

The water is dark because it is water. A bright point at 31.12741 N, 81.40332 W is a vessel-scale radar return. It was not used as a spill outline.

## What is already real

- AIS: MarineCadastre, 12,589 local positions, 402 for MMSI 538007762.
- Wind: ERA5 hourly `u10` and `v10`, 6–9 September 2019.
- Currents: Copernicus Marine daily `uo` and `vo` at 0.494 m, same window.

Those files do not create a slick boundary.

## What will not be done on this incident

- No polygon will be drawn around the hull return.
- Drift and the seven-factor ranking will not be run.
- The B0 mask will not be used as the spill.

A later scene can reopen this only if a dark patch can be separated from ordinary water and reviewed as a geometry, with that uncertainty written down.

## Consequence for the code

A pilot id must not fall back to the sample AIS CSV. A NetCDF file that lacks a wind pair or a current pair must fail rather than report 0.0. Those two guards are in place so this no-go cannot be bypassed by a silent substitute.
