# Earthdata credentials (MARINeX backend)

MARINeX never stores Earthdata secrets in the frontend. Configure the **backend** only.

## Required for

| Capability | Auth needed |
|------------|-------------|
| ASF catalogue search (metadata) | Usually no |
| ASF granule download | Yes — Earthdata Login |
| HyP3 job submit / status | Yes |
| Harmony / PO.DAAC OSCAR subset | Yes |
| GIBS WMS tiles (context layers) | No (public WMS) |

## Environment variables

Add to repo-root `.env` (gitignored):

```env
EARTHDATA_USERNAME=your_user
EARTHDATA_PASSWORD=your_app_password
# Optional bearer token (preferred for harmony-py when supported)
EARTHDATA_TOKEN=

ASF_HYP3_ENABLED=true
NASA_OSCAR_ENABLED=true
NASA_HARMONY_ENABLED=true
NASA_GIBS_ENABLED=true

# Large-file storage (same as real SAR pipeline)
MARINEX_DATA_ROOT=C:\Users\<you>\marinex_data
```

Use an [Earthdata application password](https://urs.earthdata.nasa.gov/) — not your main password in automation.

## Manual steps (you must complete)

1. Register at [Earthdata Login](https://urs.earthdata.nasa.gov/).
2. Authorize **ASF Data Access** and **PO.DAAC** data use where prompted.
3. For HyP3: accept HyP3 terms at [hyp3-api.asf.alaska.edu](https://hyp3-api.asf.alaska.edu/).
4. Install Python deps: `pip install -r backend/requirements-earthdata.txt`
5. Restart uvicorn after changing `.env`.

## Verify

```bash
curl http://127.0.0.1:8000/api/v1/earthdata/sources
```

Look for `auth_configured: true` and per-source `connectivity_tested` / `last_error` fields.
