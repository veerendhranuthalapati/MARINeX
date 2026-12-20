# MARINeX — Vessel Attribution Data Requirements & Provider Audit

## 1. Reconnaissance Findings on Existing MARINeX Data

| Source | Location | Status | Attribution Usability |
|---|---|---|---|
| **REAL_S1_V2 Raw GeoTIFFs** | `$MARINEX_DATA_ROOT/raw/sentinel1/` (72 `.tif` remain on disk) | WGS 84 `EPSG:4326` transform present (`~8.983e-5 deg/px`), **no UTC acquisition timestamp** in TIFF tags | **Blocked** for real AIS correlation without external acquisition timestamp |
| **REAL_S1_V2 NPZ Cache** | `$MARINEX_DATA_ROOT/processed/sentinel1/cache/` (2,570 `.npz`) | GeoTIFF affine tags **stripped** (`georeferenced=False`) | **Blocked** (`MISSING_GEOREFERENCING` abstention) |
| **NASA ASF / HyP3 Sentinel-1** | `backend/app/services/external_data/asf_service.py` | Full UTC `start_time`/`stop_time`, platform, polarization, footprints, GeoTIFFs | **Primary real-world SAR acquisition path** |
| **Sample AIS & Synthetic ABC** | `data/samples/sample_ais_trajectories.csv` (20 rows), `backend/fixtures/sih26143/synthetic_vessels_abc.csv` (7 rows) | Synthetic test fixtures | **Unit/demo testing only** (`SYNTHETIC_FIXTURE`) |
| **Local Bulk AIS (`raw/ais`)** | `$MARINEX_DATA_ROOT/raw/ais/` | **0 files present locally** | Requires MarineCadastre / NOAA OCM CSV or Parquet ingest |
| **Global Fishing Watch API v3** | `https://gateway.api.globalfishingwatch.org/` (`GFW_API_TOKEN`) | `/v3/vessels/search` (200), `/v3/events` (200: `GAP`, `LOITERING`, `ENCOUNTER`, `PORT_VISIT`), `/v3/4wings/report` `public-global-sar-presence:latest` (200); `/v3/vessels/{id}/tracks` (**403 Forbidden** on user-application token) | **Usable for vessel identity, behavioral events, and SAR presence**, NOT raw AIS tracks without track-tier approval |
| **NASA OSCAR Currents** | `backend/app/services/external_data/oscar_service.py` | Harmony NRT `0.25°` ocean surface `(u, v)` currents (Earthdata credentials configured in `.env`) | Coarse coastal resolution; **currents only (no wind)** |
| **ERA5 / Copernicus (`ERA5Provider`)** | `backend/app/services/environmental/era5_provider.py` | Stub (`CDS_API_KEY` unset) | Unavailable until CDS configured or NetCDF supplied |
| **Open-Meteo Archive + Marine** | `backend/app/services/environmental/open_meteo_provider.py` | Optional historical hourly 10m wind + marine currents (`OPEN_METEO_ENABLED`) | Usable non-commercial research fallback |
| **Confirmed Vessel-Spill Ground Truth** | `configs/cases/huntington_beach_20211001.json` (pipeline leak negative control) | **0 confirmed vessel-discharge incident corpora locally** | **Data-not-ready for supervised ML ranking** |

## 2. Required Operational Data Inputs

To run real-world vessel attribution (outside synthetic demos), an operator must provide:
1. **Georeferenced SAR acquisition** with valid CRS (`EPSG:4326` or projected EPSG), affine transform, and UTC acquisition start/end/center timestamps (e.g., via ASF granule + GeoTIFF).
2. **Human/verified event review tier** (`HUMAN_REVIEWED_DETECTION` or `VERIFIED_INCIDENT`) when upstream model precision is uncalibrated (e.g., B0).
3. **Historical AIS archive** covering `[t_acq - max_age - 2h, t_acq + 2h]` over the buffered search bbox (MarineCadastre / NOAA OCM Parquet via `PARQUET_AIS_DIR`, or a GFW token with `public-global-all-tracks` permission).
4. **Historical wind + ocean current fields** matching the exact UTC incident window (ERA5/CMEMS NetCDF via `NetCDFEnvironmentalProvider`, or `NASA_OSCAR_ENABLED` + `OPEN_METEO_ENABLED`).
