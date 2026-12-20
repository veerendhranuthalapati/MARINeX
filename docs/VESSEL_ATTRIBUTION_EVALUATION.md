# MARINeX — Vessel Attribution Evaluation Protocol & Baselines

## 1. Ground-Truth Taxonomy & Current Availability
MARINeX distinguishes 6 incident ground-truth categories (`ml/evaluation/attribution_eval.py`):
- `CONFIRMED_VESSEL` · `PROBABLE_VESSEL` · `MULTIPLE_PLAUSIBLE_VESSELS`
- `UNKNOWN_VESSEL` · `NO_IDENTIFIED_VESSEL` (e.g., pipeline leak negative control `huntington_beach_20211001.json`) · `UNRESOLVED_INCIDENT`

**Current Data Reality:** No confirmed vessel-spill benchmark dataset exists locally yet. All evaluation numbers reported today come from synthetic unit/benchmark fixtures (`SYNTHETIC_ATTRIBUTION_BENCHMARK`) and **must never be cited as operational real-world accuracy**.

## 2. Leakage Prevention (`validate_attribution_splits`)
- Splits are grouped strictly at the **incident level** (never randomly splitting AIS positions or overlapping time windows).
- `validate_attribution_splits(..., forbid_vessel_overlap=True)` explicitly checks whether vessel MMSIs overlap between TRAIN/VAL/TEST and reports the exact generalization claim (`unseen_vessels_and_incidents` vs `unseen_incidents_only`).

## 3. Metrics (`evaluate_ranking_method`)
- `top_1_accuracy`, `recall_at_3`, `recall_at_5`, `mrr`, `mean_average_precision`
- `candidate_generation_recall` (fraction of confirmed incidents where the true vessel enters the candidate set)
- `false_attribution_rate` (including predicting any vessel on negative-control / no-identified-vessel cases)
- `abstention_rate` & `coverage`

## 4. Five-Baseline Comparison (`compare_baselines`)
Every proposed attribution change must be benchmarked against:
1. `nearest_at_acquisition`
2. `nearest_at_release`
3. `closest_track_to_observed_spill`
4. `track_vs_backtracked_origin`
5. `drift_aware_7factor` (full MARINeX `attr_v2.0` + abstention)

On synthetic drifted-spill scenarios (`test_attribution_prefers_drift_origin_vessel_over_nearest_at_acquisition` and `test_five_baseline_comparison_and_metrics`), `nearest_at_acquisition` fails (`0.0` Top-1, `1.0` false attribution) because it selects a late passerby near $t_{\text{acq}}$ rather than the vessel present at the backtracked origin at $t_{\text{release}}$, whereas `drift_aware_7factor` ranks the origin vessel #1 and abstains cleanly on negative controls.
