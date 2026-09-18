# MARINeX — Agent Operating Guide

## Project architecture
- **Backend**: FastAPI service (`backend/`), endpoints under `/api/*`, DuckDB engine,
  PostGIS option, OpenAI-driven insight layer, deterministic rule-based attribution,
  LAGRANGIAN_MONTE_CARLO drift simulation. Sample/demo pipelines must remain working.
- **Frontend**: React/TypeScript (`frontend/`), typed API client, charting.
- **ML**: `ml/`
  - `ml/data/` — manifest system (`manifest.py`), SAR preprocessing (`transforms.py`),
    tiling, PyTorch `Dataset`s, leakage detection, synthetic SAR generator.
  - `ml/data_audit/` — dataset inventory/validation/split/report/visualization for the
    synthetic datasets (`scan_dataset`, `validate_inventory`, `create_group_aware_split`).
  - `ml/data/real/` — REAL S1 V1 + MarineCadastre AIS foundation (ADDITIVE): `storage`,
    `zenodo`, `manifest_build`, `verify`, `validate`, `scene`, `inspect`.
  - `ml/models`, `ml/losses`, `ml/training`, `ml/evaluation`, `ml/explainability`,
    `ml/inference`, `ml/drift` — synthetic baseline infrastructure.
- **Configs**: `configs/datasets/*.yaml` (catalog), `configs/data/real_s1_v1.yaml`
  (real-data spec), `configs/training/*.yaml`.
- **Scripts**: flat `scripts/*.py` entrypoints, run from repo root.
- **Docs**: `docs/`, `PROJECT_STATUS.md` (committed handoff).

## ML conventions
- PyTorch; device auto-detect CUDA/CPU; AdamW; BCE+Dice on U-Net baseline; models and
  metrics recorded in `ml/evaluation`, `ml/training`; MLflow optional, filesystem fallback.
- Metrics module is single-source (`ml/evaluation/metrics.py`). Never compute metrics
  inline.
- Frozen synthetic artifacts (DO NOT touch): `models/best_model/marinex_unet_v1.pt`,
  `models/production/metadata.json`, `BENCHMARK_SYNTHETIC_V1`, threshold `0.70`,
  T=0.2262389063835144, `reports/final_model_benchmark.md`.

## Data conventions
- **Never commit bulk data**: `data/raw/**`, `data/interim/**`, AIS partitions,
  `*.duckdb`, checkpoints, `reports/**`, `artifacts/**` are gitignored.
- **Real data root**: `$MARINEX_DATA_ROOT` (fallback `<home>/marinex_data`). Env-driven,
  never invented paths. Layout: `raw/sentinel1`, `raw/ais`, `processed/`, `manifests/`.
- **REAL_S1_V1** (Zenodo): `fetch_real_s1.py --list-only` (metadata) → `fetch_real_s1.py`
  (pilot) → `build_real_s1_manifest.py` → `verify_real_s1.py` → `validate_real_s1_pairs.py`
  → `inspect_real_s1.py` → `split_real_s1.py` → `audit_real_s1.py`.
- **Zenodo URLs come only from the API**; archives are solid 7z; images are fetched as a
  deterministic first-K subset via HTTP Range (`ml/data/real/zenodo.py`).
- **Source masks for no_oil/lookalike classes are ALL ZEROS by design** — class identity
  comes from the source archive, never from mask value. Oil-class masks: foreground 1.
- **Split rules**: group-aware at `<parent_scene_id>` (2048×2048 image product = atomic
  group). Part III (10.5281/zenodo.13761290) is LOCKED_TEST and never used for
  fitting/tuning/calibration. Leakage is a hard error — `scene.assert_no_leakage`.

## Experiment conventions
- Every run: seed config, git commit, dataset version recorded. Run dir
  `experiments/runs/<date>_<desc>_seed<N>/` with `config.yaml`, `metrics.json`,
  `model.pt`, `metadata.json`.
- Test set is locked; threshold/calibration optimized on validation only.

## Commands (local, from repo root, Windows PowerShell)
- Acquire real data metadata (no heavy bytes): `$env:MARINEX_DATA_ROOT="C:\Users\<you>\marinex_data"; & ".venv\Scripts\python.exe" scripts\fetch_real_s1.py --list-only`
- Acquire masks + pilot images (`--k 12` per class): `& ".venv\Scripts\python.exe" scripts\fetch_real_s1.py --k 12`
- Manifest + verify + pairs + inspect + split + audit:
  `& ".venv\Scripts\python.exe" scripts\build_real_s1_manifest.py` (then `verify_real_s1.py`,
  `validate_real_s1_pairs.py`, `inspect_real_s1.py`, `split_real_s1.py`, `audit_real_s1.py`)
- Tests: `& ".venv\Scripts\python.exe" -m pytest ml\tests -q`
- Synthetic training (baseline): `& ".venv\Scripts\python.exe" ml\training\train.py --config configs/training/unet.yaml` (see `configs/training/*`)

## Commands (Google Colab)
- Root: `/content/drive/MyDrive/MARINeX`; `REAL_S1_V1/raw/` holds the 7z archives.
  Set `MARINEX_DATA_ROOT=/content/drive/MyDrive/MARINeX` (full-archive extraction
  strategy documented in `docs/REAL_DATA_ARCHITECTURE.md`).
- Execute via `notebooks/marinex_ml_colab.ipynb` (orchestration only; logic lives in modules).

## Rules — no data leakage
1. Never split randomly at patch level if patches share a parent scene.
2. Group key = `parent_scene_id`; no group crosses TRAIN/VAL/TEST.
3. Training normalization stats come from TRAIN only.
4. Part III = LOCKED_TEST; zero use in selection/tuning/calibration.
5. Any overlap → hard error (`scene.assert_no_leakage`).

## Rules — no fabricated metrics/data
1. Only code paths that actually ran produce numbers (see `ml/evaluation/`).
2. sha256/md5 stats exist only for files actually downloaded; everything else is null /
   `not_downloaded` (never invented).
3. Real images have no CRS/georeference in this collection — never emit geographic
   coordinates that were not measured; set `georeferenced=false`, `crs=null`.
4. Attribution is rule-based evidence scoring; it never states "vessel X caused the spill".
5. Unmeasured: write `NOT YET MEASURED` / `PENDING EXPERIMENT`, per modern practice.

## Test matrix
- `ml/tests/` (pytest): `test_ml_units`, `test_manifest`, `test_ais`, `test_duckdb_engine`,
  `test_real_s1_foundation`. Backend tests live with the backend. Frontend: build gate.
- Full gate: backend 35/35, ML 19/19 + new foundation tests, frontend build PASS,
  QUALITY_GATE 42/42 (see `docs/QUALITY_GATE.md`).

## Notes for future agents
- Synthetic baseline is preserved and must remain green; real-data work is additive under
  `ml/data/real/` — do not rewrite existing modules.
- Docker daemon and PostGIS were offline during prior sessions; verify before relying on
  them (do not claim PostGIS verified when it is not).
- Everything large goes to `$MARINEX_DATA_ROOT`; if you need 7z subset extraction, use
  `ml/data/real/zenodo.py` (HTTP Range + py7zr). Never download 40 GB archives on the dev
  host unless disk is verified.