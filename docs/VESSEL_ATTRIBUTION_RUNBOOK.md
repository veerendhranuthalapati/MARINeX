# MARINeX — Vessel Attribution Runbook

## 1. Environment Configuration (`.env`, never committed)

```env
DATABASE_URL=sqlite:///./marinex.db
GFW_API_TOKEN=<your-gfw-v3-jwt>
GFW_API_BASE_URL=https://gateway.api.globalfishingwatch.org
PARQUET_AIS_DIR=C:\Users\<you>\marinex_data\processed\ais\partitions
OPEN_METEO_ENABLED=false
EARTHDATA_USERNAME=<optional-earthdata-user>
EARTHDATA_PASSWORD=<optional-earthdata-pass>
NASA_OSCAR_ENABLED=false
NASA_HARMONY_ENABLED=false
```

## 2. Database Migrations (Alembic)

```powershell
cd c:\Users\veere\Desktop\MARINeX\backend
..\.venv312\Scripts\alembic.exe upgrade head
```
*(In-memory/local dev SQLite also auto-creates tables via `init_db()`.)*

## 3. Running Tests

```powershell
# Backend attribution v2 + core suite
cd c:\Users\veere\Desktop\MARINeX\backend
..\.venv312\Scripts\python.exe -m pytest tests/test_vessel_attribution_v2.py tests/test_mask_characterization.py tests/test_ais_ingestion.py tests/test_end_to_end_synthetic.py tests/test_pipeline_orchestration.py tests/test_geometry.py tests/test_drift_service.py tests/test_attribution_scoring.py tests/test_ais_provider.py tests/test_uncertainty_and_quality.py -v

# ML attribution evaluation suite
cd c:\Users\veere\Desktop\MARINeX
.venv312\Scripts\python.exe -m pytest ml\tests\test_attribution_eval.py -v

# Frontend TypeScript & Vite build gate
cd c:\Users\veere\Desktop\MARINeX\frontend
npm run build
```

## 4. Reproducible Synthetic End-to-End Attribution Demo

```powershell
cd c:\Users\veere\Desktop\MARINeX
.venv312\Scripts\python.exe scripts\run_vessel_attribution_v2_demo.py
```

## 5. Starting Backend + Frontend Locally

```powershell
# Terminal 1
cd c:\Users\veere\Desktop\MARINeX\backend
..\.venv312\Scripts\uvicorn.exe app.main:app --reload --port 8000

# Terminal 2
cd c:\Users\veere\Desktop\MARINeX\frontend
npm run dev
```

Open `http://localhost:5173/intelligence/attribution` and click **Run V2 Multi-Hypothesis** to inspect 7-component scores, positive/contradictory/missing evidence, abstention banners, and 2-vessel comparison.
