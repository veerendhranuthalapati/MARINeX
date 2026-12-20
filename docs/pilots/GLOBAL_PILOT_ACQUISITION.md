# Golden Ray acquisition status

Pilot id: `global_pilot_001`. Data root: `C:\Users\veere\marinex_data\pilots\global_pilot_001`.  
Scripts: `scripts/pilots/build_golden_ray_ais.py`, `download_golden_ray_sentinel1.py`, `validate_golden_ray_sentinel1.py`.

## Acquired

**AIS.** NOAA MarineCadastre day file for 8 September 2019, then a St. Simons regional Parquet. Details are in `GLOBAL_PILOT_AIS_VALIDATION.md`. The sample AIS CSV was not used.

**Sentinel-1.** One GRD product, downloaded from the ASF datapool with the configured Earthdata login.

| Item | Value |
|---|---|
| Product | `S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A` |
| File | `raw/sentinel1/S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A.zip` |
| Bytes | 946,494,349 |
| SHA-256 | `c24be6acb1f7ec6fd4307096124286691810d3462ea56e726c8a763100e64029` |
| Product type | GRD |
| Platform | SENTINEL-1 |
| Start | 2019-09-08T11:25:19.298555 from `manifest.safe` |
| Stop | 2019-09-08T11:25:44.296925 from `manifest.safe` |
| Channels | VH and VV, identified from the measurement filenames |
| Raster size | 25,446 by 16,736 |
| CRS | EPSG:4326 from the GeoTIFF geographic key |
| Pixel spacing | 10 m range and 10 m azimuth, from the annotation XML |
| Backscatter | ESA GRD digital numbers. The calibration LUT was not applied. These rasters are not dB. |

The measurement GeoTIFF does not contain `ModelPixelScale`, so there is no single affine. Geolocation is the Sentinel-1 annotation grid: 210 points per channel. That grid spans latitude 29.519 to 31.432 and longitude −82.938 to −80.012. The incident coordinate 31.13 N, 81.413 W falls inside those bounds. The existing `extract_geotiff_transform` helper reports `missing_geotiff_crs_or_transform` because it requires an affine. The validation file records both facts.

Measurement GeoTIFFs and annotation XML are under `interim/sentinel1`. The raw zip was not modified.

## Not acquired

| Stage | Status |
|---|---|
| Spill polygon | No geometry. The documented sheen was light and patchy, and no boundary has been reviewed on this scene. |
| ERA5 wind | Downloaded. Hourly `u10` and `v10`, 6–9 September 2019, 28–33°N, 84–78°W. See `GLOBAL_PILOT_ENVIRONMENTAL_VALIDATION.md`. |
| Copernicus Marine currents | Downloaded. Daily surface `uo` and `vo`, 6–9 September 2019. See `GLOBAL_PILOT_ENVIRONMENTAL_VALIDATION.md`. |
| Drift and attribution | Not run. |

Open-Meteo was not enabled. The wind file is not passed to `NetCDFEnvironmentalProvider` by itself, because that reader fills a missing current pair with 0.0.
