# ML V3 Phase 0.18 — Recall experiment preparation

**Date:** 2026-11-11  
**Prerequisite:** [ML_V3_PHASE017_RECALL_OPTIMIZATION_REPORT.md](../../docs/ML_V3_PHASE017_RECALL_OPTIMIZATION_REPORT.md)

**Policy:** No full GPU training in this prep phase unless on a cool/cloud host. Frozen V3 checkpoint unchanged.

---

## Delivered

| Item | Status |
|------|--------|
| Masked **BCE + Tversky** (`ml/losses/masked_tversky.py`) | Unit test pass |
| **Small-slick** sampler weights (`compute_sampler_weights`) | Implemented |
| Trainer hooks in `ml_v3_phase16_cantarell_finetune.py` | `loss_mode`, `exp_dir`, V3 init |
| Launcher `scripts/ml_v3_phase18_recall_experiment.py` | B and D |
| UI: Cantarell V3 experimental panel | Detection → **Cantarell V3 U-Net** |
| API | Already `/api/v1/ml/cantarell-v3/experimental/*` |

---

## Experiments

| ID | Dir | Init | Loss / sampler |
|----|-----|------|----------------|
| **B** | `experiments/ml_v3/cantarell_recall_tversky_v1` | V3 best | `bce_tversky` (β=0.7) |
| **D** | `experiments/ml_v3/cantarell_small_slick_sampler_v1` | V3 best | `bce_dice`, fg_boost **5**, small-slick **×2** |

**CPU smoke (2 steps):** Experiment **B** — val micro Dice **0.616** after 1 epoch partial (not a final model).

---

## Launch (full train — cool GPU only)

```powershell
& ".venv\Scripts\python.exe" scripts\ml_v3_phase18_recall_experiment.py --experiment B --train --fresh
& ".venv\Scripts\python.exe" scripts\ml_v3_phase18_recall_experiment.py --experiment D --train --fresh
```

Run **one** experiment at a time. Compare on **val only**; lock test once per experiment (same protocol as 0.16).

---

## Frozen references

- V3: `6bffa438…` @ epoch **15**
- SOS: `b7e0c4c8…` (unchanged)
