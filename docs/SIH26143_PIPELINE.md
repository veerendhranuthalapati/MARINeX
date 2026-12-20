# SIH26143 pipeline

## Orchestrated steps

1. Register observation / attach scene to incident
2. Run detection (`MOCK` for demo; `PRODUCTION_ML` optional, CPU/GPU)
3. Characterize slick polygon (+ optional mask components)
4. Resolve environmental forcing
5. Hindcast + optional forecast drift
6. Query AIS tracks in origin time/space window
7. Rank candidates with evidence strings
8. Generate markdown/PDF-ready report

## API

- `POST /api/v1/incidents` — create
- `POST /api/v1/incidents/{id}/detect` — detection
- `POST /api/v1/drift/{slick_id}/simulate`
- `POST /api/v1/attribution/{slick_id}/run`
- `POST /api/v1/pipeline/incidents/{incident_id}/slicks/{slick_id}/run` — chained post-detection
- `POST /api/v1/demo/seed` + `POST /api/v1/demo/cases/incident_complete`

The post-detection orchestrator skips environment, drift and legacy attribution by
default because its only built-in forcing is synthetic. For a demonstration,
`?allow_demo_environment=true` enables synthetic environmental conditions and
drift, with `DEMO` step status and `DEMO_FALLBACK` provenance. Legacy attribution
remains skipped; use the V2 attribution endpoint for evidence-based analysis.
V2 defaults to no demo fallback and abstains when demo forcing is requested.
The legacy environment, drift, attribution and report endpoints use synthetic
forcing and are restricted to slicks attached to a `DEMO` incident. Their
outputs are labeled `DEMO_DATA`; operational and unlinked slicks cannot use
these legacy paths. Existing historical ledger entries are not rewritten and
need individual review. Attribution V2 persists its full run, including an
abstention, and the candidate page reloads the latest run before legacy results.

When production authentication is enabled, the frontend prompts for the server's
API bearer token after an unauthorized response. The token is kept in page memory
and must be entered again after a reload. Use HTTPS in deployment.

## Demo command

```powershell
# Terminal 1 — backend
cd backend
..\.venv312\Scripts\uvicorn.exe app.main:app --reload --port 8000

# Terminal 2 — synthetic demo
..\.venv312\Scripts\python.exe scripts\run_sih26143_synthetic_demo.py
```
