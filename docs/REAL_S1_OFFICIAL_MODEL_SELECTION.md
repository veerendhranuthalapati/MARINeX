# REAL_S1 official model selection (Stage C)

## Default behaviour

- **Training:** `--selection full_val` scores **all 386 VAL scenes** every epoch.
- **Checkpoint promotion:** lexicographic key from `ml/evaluation/real_s1_val.py`:
  1. Global precision ≥ 0.70 reachable on VAL
  2. Recall at highest threshold with P ≥ 0.70
  3. AP_grid

## Exploratory subset monitoring (not official selection)

- `scripts/launch_retrain_v2_run.ps1` enables `--val-epoch-subset 120 --val-full-on-best` only with **`-EnableEpochValSubset`**.
- Historical runs that selected on 48-scene or 120-scene caps must be labelled **subset selection** in reports.
- Post-audit **C0** campaign argv uses full VAL each epoch (no 120-scene subset).

## Read-only verification

```powershell
python scripts/real_s1_eval_checkpoint.py --experiment full_20261105_slow_seed42 --checkpoint checkpoint_best.pt
```

Outputs: `reports/real_s1_eval/<experiment>/<checkpoint>/summary.json`

## Leakage

V1 split is immutable. Correction proposals live in `reports/real_s1/stage_c/SPLIT_LEAKAGE_HANDOFF.json`.