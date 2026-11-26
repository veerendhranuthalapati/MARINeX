# MARINeX NASA Earthdata integration report

## Integration architecture

- **Backend module**: `backend/app/services/external_data/` (ASF, HyP3, Harmony, OSCAR, GIBS, registry, provenance).
- **API**: `/api/v1/earthdata/*` (`backend/app/api/v1/earthdata.py`).
- **Storage**: `$MARINEX_DATA_ROOT/external/{asf,hyp3,oscar,harmony,gibs}/` via `storage.py`.
- **Evidence**: `EvidenceService.record_external_dataset` for imports with full provenance payloads.
- **Drift**: OSCAR currents optionally **overlay** ocean current components when `NASA_OSCAR_ENABLED` + `NASA_HARMONY_ENABLED` + Earthdata auth succeed; wind remains from existing snapshot/demo.
- **ML**: Production U-Net **unchanged**; HyP3 compatibility documented at `GET /earthdata/compatibility/hyp3`.

## Packages (`backend/requirements-earthdata.txt`)

`asf-search`, `hyp3-sdk`, `harmony-py`, `netCDF4`, `xarray`

## Real connectivity tests (this environment)

| Integration | Result |
|-------------|--------|
| ASF `asf_search` bbox query | **FULLY_INTEGRATED_AND_TESTED** — example granule `S1A_IW_GRDH_1SDV_20240113T010330_20240113T010355_052081_064B6D_A8B7` (Arabian Sea box) |
| GIBS WMS GetCapabilities | **OK** (registry probe) |
| GIBS WMS GetMap tile proxy | **IMPLEMENTED** — returns bytes; validate layer/date in UI (small/error payloads possible for bad TIME) |
| Harmony OSCAR subset | **IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED** — submit fails without Earthdata Login |
| HyP3 RTC submit | **IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED** |
| ASF download | **IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED** |
| Giovanni / OpenScienceLab / Worldview | **EXTERNAL_RESEARCH_LINK_ONLY** |

## Frontend

- `/satellite-discovery` — ASF search, map footprints, Vertex link, download queue.
- `/research` — source registry + external research links.
- Detection — optional HyP3 panel.
- Drift — OSCAR environmental panel.
- Map — optional NASA GIBS context layer (not SAR).

## Tests

- `backend/tests/test_earthdata_integration.py` (42 total backend tests passing with venv earthdata packages).
- `npm run build` — PASS.

## Manual setup (you have an Earthdata account)

Add to **repo-root** `.env` (not committed):

```env
EARTHDATA_USERNAME=<your user>
EARTHDATA_PASSWORD=<application password>
NASA_OSCAR_ENABLED=true
NASA_HARMONY_ENABLED=true
ASF_HYP3_ENABLED=true
MARINEX_DATA_ROOT=C:\Users\<you>\marinex_data
```

Restart uvicorn. Confirm `GET /api/v1/earthdata/auth/status` → `auth_configured: true`.

## Known limitations

- OSCAR grid 0.25° — coarse for coastal cases; UI warns.
- GIBS tile TIME dimension must match layer availability.
- HyP3 RTC ≠ MARINeX training preprocessing — adapter not built; no auto-inference.
- Harmony/OSCAR live tests not claimed without your credentials in `.env`.
