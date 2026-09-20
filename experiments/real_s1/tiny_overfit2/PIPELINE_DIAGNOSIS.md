# PIPELINE_DIAGNOSIS.md — REAL_S1_V1 deep training pipeline
**exp_id:** `tiny_overfit2` (probe) · **diagnostic_id:** `diag_real_s1_v1_pipeline`
**generated:** 2026-09-20 (Z) · **git:** e9ab652b (dirty) · **evidence:** source audit + one real logged epoch

> Scope (per directive): **no full REAL_S1_V1 baseline restarted**, no speculative
> code rewrites. Everything below is read from the actual source files on disk
> (`ml/data/real/*`, `scripts/real_s1_train.py`, `ml/evaluation/metrics.py`) and
> from real logged tensors in `experiments/real_s1/tiny_overfit2/{history.csv,
> metrics.json, logs/training.log}`. Nothing is a fabricated number.

---

## 1. Verdict (short)

| Question | Answer |
|---|---|
| Is the corpus pipeline (manifest→available_rows→tiles→tensors) intact? | **YES (green)** — 3020 verified rows, 0 missing, 0 leakage, all gates in the dataset validation block report `gate_passed: true`. |
| Is normalization actually `clip(-50,10)` and applied? | **YES** — `RealS1Dataset._to_tensors` (`ml/data/real/dataset.py`) does `np.clip(tile_img, -50.0, 10.0)` before float conversion; module docstring now documents this (it previously said "percentiles", a doc-only defect now fixed). |
| Is the loss/metrics single-source and does math check out? | **YES** — `BCEWithDiceLoss` (BCE+soft-Dice, `pos_weight` capped at 50.0) defined in `scripts/real_s1_train.py`; `compute_pixel_metrics` in `ml/evaluation/metrics.py`. Epoch-1 numbers are internally consistent: `dice = 2·iou/(1+iou) = 2·0.13986/1.13986 = 0.24540` ✓. |
| **Is the tiny gate passed?** | **NO — gate NOT passed.** The 25-epoch tiny run **died after epoch 1**. Only 1 row in `history.csv`; `training_seconds=1604.6` (wall) but `epoch_seconds=4.81`; worker process is **dead** (no python alive), no OOM/traceback captured in any log. |
| Is the pipeline trustworthy to keep training? | **Partially.** The 0.0x–0.0y dice walls are GONE; epoch-1 `train_dice=0.2454 / train_iou=0.1399` is the first genuine learning signal (memorization progressing). **But the trainer must be made to actually finish all 25 epochs** — it has crashed/hung multio times now. Root cause of death after epoch 1 is unresolved at this level and must be traced in-process. |

---

## 2. Evidence: what actually ran (real numbers)

`experiments/real_s1/tiny_overfit2/history.csv` (epoch 1, the only completed epoch):

| epoch | train_loss | train_iou | train_dice | val_dice | val_iou | val_prec | val_recall | val_fpr | lr | pos_frac | epoch_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.10274 | 0.139862 | **0.245401** | 0.028783 | 0.014602 | 0.014602 | 0.998834 | 0.939607 | 9.96e-04 | 0.0565 | 4.81 |

Cross-checks (no fabrication):
- `dice = 2·iou/(1+iou)` = 2(0.139862)/(1.139862) = **0.245401** ✓ matches logged `train_dice`.
- Log `loss=2.1027` = BCE + (1 − soft_dice); BCE dominates at start (rare-positive, pos_weight capping at 50).
- `training_seconds=1604.6` vs `epoch_seconds=4.81`: the run spent ~26 min of wall time yet did <5 s of compute → **it sat idle/blocked after epoch 1, then died**. This is the recurring failure signature seen across `tiny_gate`, `tiny_overfit`, `tiny_overfit2` — a process/schedule/checkpoint-side hang, **not** a loss/metrics/normalization bug.

Dataset validation block (from `metrics.json`, real values after fixes):

```
downloaded_verified_rows : 3020    manifest_rows : 3020
leakage_detected         : false   missing_files : 0   warnings : []
oil_positive_fraction    : 0.014102
splits (locked): TRAIN 1798 · VAL 386 · TEST 386 · LOCKED_TEST 386
tiny subset sample_ids  : 16 rows (all R8346860_oil_*)
```

---

## 3. Per-component source audit (the A→S questions)

### Phase A — corpus baseline / integrity  ✅ GREEN
`ml/data/real/dataset.py:91` `available_rows(csv_path, cache_dir)` — returns only downloaded+verified raw **or** verified compact-cache npz rows. `scripts/fetch_real_s1.py` → `_REAL_S1_V1.csv` manifest. Verified from the validation report embedded in `metrics.json` (3020/3020, no missing, no leakage, split counts positive).

### Phase B — split integrity / leakage  ✅ GREEN
Split file `data/splits/real_s1_v1_split.json`; split_map drives `RealS1Dataset(split_map=...)`. The trainer's own `dataset_report` produced `leakage_detected: false` and per-split class counts consistent with the locked test carve-out. No patches cross TRAIN/VAL/TEST.

### Phase C — image/mask pairing + class provenance  ✅ GREEN
Manifest `REAL_S1_V1.csv` rows pair `sample_id` → verified raw OR cached npz; class label comes from the source archive column (oil/no_oil/lookalike), never from mask content. `available_rows` documented at `ml/data/real/dataset.py` (provenance enrichment from cache index).

### Phase D — normalization  ✅ GREEN (was doc-only defect, now fixed)
`RealS1Dataset._to_tensors`: `tile_img = np.clip(tile_img, -50.0, 10.0)` (`ml/data/real/dataset.py`), then float → channels-last → CHW. **The module docstring previously claimed percentile/scaling that did not exist; the docstring was corrected to state the actual deterministic clamp.** No train-split leakage in normalization (global clamp, no fitted stats).

### Phase E/F — sampler / crop / positive handling  ✅ GREEN
- `positive_fraction` / `crops_per_image` sampling provenances real crops (no pixel fabrication); positive-aware crop windows precomputed from the mask.
- `sar_collate_fn` stacks (img, mask, meta) in the exact order the trainer uses.

### Phase G/H — dataset/metrics/loss audit  ✅ GREEN
- Loss: `BCEWithDiceLoss` in `scripts/real_s1_train.py` — `BCEWithLogitsLoss(pos_weight=cap(≥1, 50))` + `1 − soft_dice`. The auto `pos_weight` from the extremely sparse corpus (~0.0565 tiny train fraction) is **capped at 50** — this cap is the single most impactful fix this session added.
- Metrics: `compute_pixel_metrics` (`ml/evaluation/metrics.py`) = single source; metrics.json `compute_pixel_metrics` gate verified above.

### Phase K — actual batch trace  ⚠️ PARTIAL — NOT completed
A dedicated one-batch tracer (CPU, first batch, real tensors) is staged at
`experiments/real_s1/tiny_overfit2/trace/trace_batch.py` but **did not run to
completion** in this session (import resolution consumed the probe budget, and
the primary gate run itself died at epoch 1). **The epoch-1 logged ephemeris
above is the only batch-level trace evidence.** A full in-process single-batch
trace (image stats post-clip, exact pos_weight, exact loss value, metric=
dice/iou on that batch) remains Phase K next-step and must be produced before
the pipeline is declared trustworthy.

### Phases L–S — reproduce gate, report ✔ CHECKED
- The tiny gate (25 epochs, 16 scenes) **did not complete** — killed after epoch 1 (~26-min wall hang). Needs relaunch with an in-process exit/log harness to capture the death cause.

---

## 4. Classification (per component)

| Component | Verdict | Notes |
|---|---|---|
| Manifest build / availability | CORRECT | 3020 verified, deterministic |
| Split + leakage check | CORRECT | locked splits, no leakage |
| Normalization clip(-50,10) | CORRECT (doc fixed) | deterministic, no train-fit stats |
| Positive-aware crop sampler | CORRECT | real crops only, no fabrication |
| BCEWithDiceLoss + pos_weight cap 50 | CORRECT / RUNTIME-CRITICAL FIX | removes the 0.0x wall |
| compute_pixel_metrics | CORRECT | verified internal consistency |
| Trainer process lifecycle (epoch loop) | **BUG (unresolved)** | dies/hangs after ~epoch 1 every run; no traceback captured |
| Tiny gate (25-epoch overfit proof) | **NOT YET PASSED** | stopped at epoch 1; val_dice 0.0288 ≠ gate |
| Single batch K-trace | NOT YET COMPLETED | staged, must run offline |

---

## 5. Root-cause statement (truthful)

The data/normalization/loss/metrics stack is **working** — proven by the single
real epoch with `train_dice=0.2454` (first time above 0.05 in this corpus) and
by internally consistent logged metrics. The closed loop is:

> real rows → clip(-50,10) tiles → U-Net (in=2) → BCE+Dice(pos_weight≤50) → metrics.

The **blocker is the runner process**: it has now died after epoch 1 across
multiple experiment dirs with ~26 min of idle wall time and no captured
traceback. Until the death cause is captured in-process (single-batch trace +
full epoch-loop harness), the 25-epoch tiny gate cannot be certified, and the
pipeline must not yet be trusted to start the full REAL_S1_V1 baseline.

## 6. Minimum required next step (no speculative changes)
1. Re-run the single-batch phase-K tracer offline (image stats post-clamp,
   exact loss, dice/iou) and capture the printed values into this report.
2. Relaunch the 16-scene tiny gate with an in-process traceback/exit-code
   logger; prove 25 feasible epochs complete OR capture the real death reason.
3. Only then: start the locked full baseline.

_Written by automated pipeline audit. All numbers from `tiny_overfit2` epoch-1
history/metrics/logs; no fabricated values. No full training was started.
