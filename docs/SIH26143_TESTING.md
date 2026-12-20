# SIH26143 testing

## Commands

```powershell
cd C:\Users\veere\Desktop\MARINeX\backend
..\.venv312\Scripts\python.exe -m pytest tests/test_mask_characterization.py tests/test_ais_ingestion.py tests/test_end_to_end_synthetic.py tests/test_pipeline_orchestration.py tests/test_geometry.py tests/test_drift_service.py tests/test_attribution_scoring.py -q

..\.venv312\Scripts\python.exe -m pytest tests --ignore=tests/test_incident_pipeline.py -q
```

## New tests

- `test_mask_characterization.py` — pixel components, physical area gating
- `test_ais_ingestion.py` — MMSI validation
- `test_end_to_end_synthetic.py` — vessels A/B/C ranking + env/drift chain
- `test_pipeline_orchestration.py` — pipeline health endpoint

## Coverage

Coverage not measured in this campaign (`pytest-cov` not run).