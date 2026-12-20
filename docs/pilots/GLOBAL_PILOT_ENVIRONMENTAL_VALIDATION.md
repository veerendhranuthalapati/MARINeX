# Golden Ray environmental forcing

## Wind — acquired

| Item | Value |
|---|---|
| Source | Copernicus Climate Data Store |
| Dataset | `reanalysis-era5-single-levels` |
| File | `raw/wind/era5_u10_v10_20190906_20190909.nc` |
| Bytes | 276,400 |
| SHA-256 | `e911a9240b5a1e4922992e3977da8db3f80f525da75a28103156c537487bcfc3` |
| Variables | `u10`, `v10` |
| Units | m s-1 |
| Grid | 28–33°N, 84–78°W |
| Time | hourly, 2019-09-06T00:00 through 2019-09-09T23:00 (96 hours) |
| Licence | Copernicus ERA5, accepted on the dataset page |

The Sentinel-1 acquisition at 11:25 UTC on 8 September 2019, and the 1.5, 4, 8 and 12 hour age hypotheses before it, fall inside this window.

## Currents — acquired

| Item | Value |
|---|---|
| Source | Copernicus Marine Service |
| Dataset | `cmems_mod_glo_phy_my_0.083deg_P1D-m`, version 202311 |
| Product | `GLOBAL_MULTIYEAR_PHY_001_030` |
| File | `raw/currents/cmems_uo_vo_20190906_20190909.nc` |
| Bytes | 99,142 |
| SHA-256 | `8fb3e1775f47a537887d28cb2cd11991c8a5183c00631fb1f683a85a321f152b` |
| Variables | `uo`, `vo` |
| Units | m s-1 |
| Depth | 0.494 m, the dataset surface level |
| Grid | 28–33°N, 84–78°W |
| Time | daily, 2019-09-06 through 2019-09-09 (4 timestamps) |
| Native resolution | daily means, not hourly observations |

The 11:25 UTC acquisition on 8 September and the 12-hour age hypothesis on the evening of 7 September fall inside these four daily fields. The currents are not hourly. Any use between the daily timestamps has to be an explicit interpolation, recorded as such.

## Combined use

Wind and currents are in separate files. `NetCDFEnvironmentalProvider` writes 0.0 for whichever pair is missing. Neither file may be passed to that reader alone.
