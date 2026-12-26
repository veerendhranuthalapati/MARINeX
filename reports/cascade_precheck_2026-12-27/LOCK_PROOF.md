# TEST and Part III lock proof | 27 December 2026

This precheck did not load REAL_S1 TEST rasters or Zenodo Part III 13761290.

## Paths opened by the source-control run

`reports/cascade_precheck_2026-12-27/access_log.json` lists every path opened by `scripts/cascade_source_control_check.py`. Those paths are the shared-product CSV, two 2022 GulfOilSAR GeoPackages, the local classifier checkpoint, and development SAFE zips. The held-out zip `S1A_IW_GRDH_1SDV_20220930T135205_20220930T135234_045235_05682E_94EF.zip` is absent from that log. The log records `test_opened: false` and `part_iii_opened: false`.

## Logs

- `reports/cascade_precheck_2026-12-27/source_control.log` records grouping freeze, CPU classifier load, development scoring, and completion. It contains no TEST or Part III load.
- `experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/metrics.json` records `test_evaluated: false`.
- `reports/cascade_2026-12-26/cascade_a1b_vh_vv/summary.json` and `cascade_s1_vh_vv/summary.json` record `test_evaluated: false`.
- `reports/cascade_2026-12-26/cascade_a1b_vh_vv/run.log` and `cascade_s1_vh_vv/run.log` score VAL 386/386 only.

## Other reads in this precheck

Classifier reconciliation read VAL prediction files only: local `val_proba.npz` and Colab `VAL_predictions.csv` inside `C:\Users\veere\Downloads\MARINeX_scene_results.zip`. Cache index metadata was grepped earlier in the session and listed TEST sample ids; no TEST `.npz` cache file was opened.

## Not opened

- `$MARINEX_DATA_ROOT/processed/sentinel1/cache/` TEST products
- Zenodo record 13761290 / Part III archives
- Held-out GulfOilSAR group G02 SAFE zip
