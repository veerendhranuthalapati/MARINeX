# MARINeX — Vessel Attribution Limitations & Readiness Classification

## 1. Status Verdict: **Technically Implemented — Data-Not-Ready for Real-World Attribution**

While all backend schemas, AIS/GFW adapters, geospatial transforms, ensemble drift, 7-factor matching, abstention gates, UI panels, and tests are implemented, **real-world operational attribution remains blocked by external data availability**:

1. **Historical AIS Tracks:**
   - `$MARINEX_DATA_ROOT/raw/ais/` is empty locally.
   - The configured GFW API v3 token returns `200 OK` for vessel search/registry, behavioral events (`GAP`, `LOITERING`, `ENCOUNTER`, `PORT_VISIT`), and 4Wings `public-global-sar-presence:latest`, **but returns `403 Forbidden` for `public-global-all-tracks:latest`**. Without local MarineCadastre/NOAA AIS Parquet partitions or GFW track authorization, track-level attribution abstains (`AIS_TRACKS_RESTRICTED` or `NO_AIS_COVERAGE`).
2. **REAL_S1_V2 Georeferencing & Timestamps:**
   - The 2,570 cached `.npz` files lack affine transforms, and even the 72 raw Zenodo GeoTIFFs on disk lack UTC acquisition timestamps. Real-world attribution requires geolocated acquisitions with UTC timestamps (e.g., NASA ASF Sentinel-1 products).
3. **Upstream Detection Precision (B0):**
   - `REAL_S1_V2` B0 validation precision maxes at `0.1274` with `0.2228` look-alike pixel FPR. Therefore `UNVERIFIED_MODEL_DETECTION` events automatically abstain until human-reviewed or independently confirmed.
4. **Historical Wind & Ocean Current Forcing:**
   - `CDS_API_KEY` (ERA5) is not configured; `OSCAR L4` (`0.25°`) provides currents only and is coarse in coastal zones; Open-Meteo is gated behind `OPEN_METEO_ENABLED`.
   - The 2D Lagrangian ensemble engine omits 3D oil weathering, emulsification, and sub-grid coastal hydrodynamics (OpenDrift/OpenOil not installed).
5. **No Labeled Vessel-Attribution Ground Truth:**
   - No verified historical vessel-discharge dataset exists locally to calibrate score weights or train ML rankers. Scores remain **investigative compatibility rankings**, not probabilities of guilt or causation.
6. **Non-Transmitting ("Dark") Vessels & AIS Gaps:**
   - AIS silence or absence from a provider archive never proves a vessel was absent.
