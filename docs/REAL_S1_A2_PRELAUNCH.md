# REAL_S1 — baseline freeze, A1, full-VAL protocol, GPU safety, A2 pre-launch

Status: **A2 is prepared but NOT started.** It waits for your approval of §6.

## 1. Baseline `full_20261105_slow_seed42`: frozen and re-evaluated on all 386 VAL scenes

**Preservation.** `scripts/real_s1_freeze_experiment.py` hashed all 13 files with sha256 and made them read-only. The manifest is `experiments/real_s1/full_20261105_slow_seed42.integrity.json`, kept outside the run directory. Verification was re-run after every step of this work, most recently after the last dry run: `integrity OK: 13 files unchanged`. No checkpoint or production model was written. The checkpoint sha256 was also checked before and after each evaluation.

**Saved checkpoints.** Only two distinct weight sets exist on disk:

| file | epoch | sha256 (prefix) | note |
|---|---|---|---|
| `checkpoint_best.pt` | 14 | `3cf48204` | selected by `best_val_dice` = **0.2751** (Dice@0.5 on the fixed 48-scene subset) |
| `checkpoint_last.pt` | 20 | `9d0fc05d` | last completed epoch |
| `checkpoint_preeval.pt` | 20 | identical weights to `last` | not evaluated separately |

Epochs 1–13 and 15–19 were not kept, because the trainer overwrites `last` and `best`. "Best on 386" can therefore only mean best of these two.

**Full-VAL results** (protocol `real_s1_full_val_v1`: 386 scenes, 184 oil / 115 no-oil / 87 look-alike; GT oil pixel fraction 1.37 %). The evaluator is `scripts/real_s1_eval_checkpoint.py`, which is read-only. Outputs are in `reports/real_s1_eval/full_20261105_slow_seed42/`. The 95 % CIs come from a class-stratified scene bootstrap with 1000 replicates. Scenes may share acquisitions, so the intervals can be optimistic.

| metric | epoch 14 (`best`) | epoch 20 (`last`) |
|---|---|---|
| global precision ≥ 0.70 reachable? | **NO.** Max global P is 0.143 at thr 0.91 (R 0.326) | **NO.** Max global P is 0.122 at thr 0.77 |
| bootstrap replicates where 0.70 is reachable | 3.5 % (only at thr 0.999, R ≈ 0.0001) | 0.8 % |
| AP_grid, global | **0.1149** [0.082, 0.174] | 0.0937 [0.067, 0.144] |
| AP_grid, oil scenes only | 0.692 | 0.651 |
| report threshold (max global Dice, since the target is unreachable) | 0.70 | 0.66 |
| global P / R / Dice / IoU at report thr | 0.136 / 0.538 / 0.217 / 0.122 | 0.119 / 0.467 / 0.190 / 0.105 |
| ↳ 95 % CI for P, R, Dice | [0.098, 0.191], [0.461, 0.603], [0.164, 0.286] | [0.084, 0.171], [0.384, 0.535], [0.140, 0.256] |
| oil-scene P / R / Dice at report thr | 0.829 / 0.538 / 0.653 | 0.853 / 0.467 / 0.604 |
| oil-scene operating point (P ≥ 0.70) | thr 0.46, **R 0.639** | thr 0.44, R 0.588 |
| no-oil pixel FPR at report thr | 0.0095 [0.0002, 0.026] | 0.0092 |
| look-alike pixel FPR at report thr | **0.190** [0.136, 0.248] | 0.194 |
| look-alike share of all false positives | **90.8 %** | — |
| object P / R / F1 @0.65, min area 100 px | 0.170 / 0.179 / **0.174** [0.147, 0.204] | 0.173 / 0.101 / 0.128 |
| scenes flagged at least once @0.65: oil / no-oil / look-alike | 90.2 % / 6.1 % / 88.5 % | 79.3 % / 5.2 % / 89.7 % |
| selection key [reachable, R@P≥0.7, AP_grid] | [0, 0, **0.1149**] | [0, 0, 0.0937] |

Threshold-wise view for epoch 14. All 101 thresholds are in `summary.json → by_threshold`.

| thr | global P | global R | global Dice | oil-scene P | oil-scene R | no-oil FPR | look-alike FPR |
|---|---|---|---|---|---|---|---|
| 0.10 | 0.078 | 0.826 | 0.143 | 0.271 | 0.826 | 0.0421 | 0.404 |
| 0.30 | 0.115 | 0.701 | 0.198 | 0.602 | 0.701 | 0.0145 | 0.280 |
| 0.50 | 0.127 | 0.624 | 0.212 | 0.728 | 0.624 | 0.0113 | 0.232 |
| 0.70 | 0.136 | 0.538 | 0.217 | 0.829 | 0.538 | 0.0095 | 0.190 |
| 0.80 | 0.139 | 0.473 | 0.215 | 0.878 | 0.473 | 0.0086 | 0.163 |
| 0.90 | 0.143 | 0.347 | 0.203 | 0.930 | 0.347 | 0.0064 | 0.117 |
| 0.95 | 0.141 | 0.208 | 0.168 | 0.957 | 0.208 | 0.0026 | 0.073 |
| 0.99 | 0.135 | 0.023 | 0.039 | 0.977 | 0.023 | 0.0004 | 0.008 |

**Answer: yes.** The checkpoint selected on 48 scenes (epoch 14) is also the better of the two saved checkpoints on all 386 scenes. A paired scene bootstrap over the same 1000 resamples, epoch 14 minus epoch 20:

| difference | point | 95 % CI | share of replicates where e14 > e20 |
|---|---|---|---|
| AP_grid | +0.021 | [+0.013, +0.036] | 100 % |
| max-threshold global Dice | +0.027 | [+0.019, +0.042] | 100 % |
| global Dice@0.5 | +0.030 | [+0.020, +0.043] | 100 % |

Caveats:
- This compares 2 checkpoints, not 20 epochs.
- Neither checkpoint gets near global precision 0.70. Look-alike false positives make up 91 % of all FP pixels.
- Oil-scene precision is high (0.83 at thr 0.70). The global failure is a look-alike problem, which is exactly what A2 targets.

**Epoch-14 headline, used as the A2 reference:** global P ≥ 0.70 NOT REACHABLE; AP_grid 0.1149; look-alike FPR 0.190 at thr 0.70; object F1 0.174.

## 2. A1 — Dice on positive crops only (bookkeeping change; no training run)

Code: `scripts/real_s1_train.py` `BCEWithDiceLoss(pos_weight, dice_mode)`.

Let r_s = (2·I_s + ε)/(S_s + G_s + ε) for crop s in a batch of B, where ε = 1e-6.

- Baseline (`per_sample`, unchanged expression):
  D_old = 1 − (1/B)·Σ_s r_s = (1/B)·Σ_{G_s>0}(1 − r_s) + (1/B)·Σ_{G_s=0}(1 − r_s).
- A1 (`positive_only`): D_new = (1/B)·Σ_{G_s>0}(1 − r_s).

Two facts give the result:
- r_s depends only on crop s's own probabilities.
- On an empty crop, 1 − r_s = S_s/(S_s + ε).

So for any pixel i of a positive crop, ∂D_old/∂p_i = ∂D_new/∂p_i = −(1/B)·∂r_s/∂p_i. **The gradients on positive crops are identical**, because the normalisation stays the original B.

On empty crops:
- D_new contributes exactly 0.
- D_old contributed the near-constant S_s/(S_s + ε). Its gradient is ε/(B(S_s + ε)²) per probability, at most about 7.5e-12 per logit measured on the real training epoch.
- BCE (all crops, pos_weight unchanged) is untouched.
- D_old − D_new = (1/B)·Σ_{G_s=0} S_s/(S_s + ε), which was 0.713 per crop on the measured epoch.

Unit tests (`ml/tests/test_real_s1_round1.py`, float64):

| test | asserts |
|---|---|
| `test_a1_positive_crop_gradients_identical_and_empty_crops_zero` | positive-crop gradients bit-identical (`torch.equal`); empty-crop gradient = pure BCE; old − new loss = Σ S/(S+ε)/B to 1e-12; old/new empty-crop gradient gap within the analytic bound |
| `test_a1_per_sample_mode_is_the_exact_baseline_expression` | `per_sample` reproduces the old formula bit-exactly |
| `test_a1_identical_positive_crops_regardless_of_batch_composition` | the same positive crop gets the same gradient whatever empty crops share the batch, under both modes |
| `test_a1_all_empty_batch_has_zero_dice_and_finite_grad` | all-empty batch: Dice term 0, finite gradient |

Both modes now log `train_bce`, `train_dice_positive` and `train_dice_empty` every epoch, so the loss is readable even when `per_sample` is used.

## 3. Validation protocol `real_s1_full_val_v1` (all future selection)

Code: `ml/evaluation/real_s1_val.py`. All metric arithmetic is in `ml/evaluation/metrics.py`, and the new functions there are additive.

- **Scope.**
  - Every epoch is scored on **all 386 VAL scenes**. The trainer refuses `--val-max-scenes` under `full_val`, and refuses to run if any VAL scene is missing.
  - A scene that fails to load is a hard error.
- **Per-scene storage.** Exact confusion counts (tp, fp, fn, tn) are kept at 101 thresholds (0.01–0.99, 0.995, 0.999), together with object counts at 0.3/0.5/0.65/0.8/0.9 (min area 100 px).
  - Each epoch writes `val/epoch_NN_scenes.npz` and `val/epoch_NN_summary.json`.
  - Any metric can be recomputed later without re-running the model.
- **What is reported** (every epoch and for every evaluated checkpoint):
  - Global pixel P/R/Dice/IoU.
  - The same metrics on oil scenes only.
  - No-oil and look-alike pixel FPR, plus each class's share of false positives.
  - Object P/R/F1, and the share of scenes flagged at least once per class.
  - The full threshold table and AP_grid.
  - Stratified scene-bootstrap 95 % CIs. In each replicate the threshold is chosen again.
- **Operating point.** The highest recall with global precision ≥ 0.70.
  - The *highest* threshold that still achieves ≥ 0.70 and its recall are also reported. Your wording was "recall at the highest threshold that achieves precision ≥ 0.70", and in practice that highest threshold gives recall ≈ 0. Selection uses max recall subject to P ≥ 0.70, and both numbers are shown.
  - If no threshold reaches 0.70, the summary says **NOT REACHABLE** and gives the maximum precision achieved. Dice is reported at the max-Dice threshold, labelled as such.
- **Model selection key**, compared in order: (target reachable, recall at P ≥ 0.70, AP_grid).
  - If no epoch reaches 0.70, as for the baseline, AP_grid decides.
- **TEST and LOCKED_TEST.**
  - The trainer writes `test_evaluated: false` and does not save TEST predictions.
  - TEST is used only after model selection and the threshold are frozen, and only as a separate, explicit step.
  - Part III (LOCKED_TEST) is never read by any of this code.

## 4. GPU safety (one config, inherited everywhere)

`configs/gpu_safety.yaml` → `ml/utils/gpu_safety.py`:

| setting | value |
|---|---|
| pause GPU work at | **≥ 86 °C** (you asked for ≤ 88) |
| resume once | ≤ 78 °C |
| **emergency stop** | **≥ 90 °C**: the process exits with code 3 |
| one pause longer than 900 s | escalates to an emergency stop |
| no reading for 15 s | treated as hot, so work pauses |
| supervisor after an emergency stop | waits ≥ 600 s **and** ≤ 70 °C, then resumes; gives up after 3 stops (exit 4) |

- Command-line flags can only make these limits stricter. Looser values raise an error, and a unit test checks this.
- GPU firmware, driver and power limits are not touched.

Scripts that read this file:
- `real_s1_train.py`
- `real_s1_eval_checkpoint.py`
- `real_s1_round1_analysis.py`
- `run_real_s1_supervised.ps1`
- `real_s1_dashboard.py` (display only)

`test_gpu_scripts_inherit_central_safety_config` fails if any of these scripts hard-codes a limit. Any future script should use `GpuSafetyWatcher(load_policy(), ...)`.

Measured under these limits during the two evaluations:
- Epoch 14: 30 pauses, 611 s paused in total, peak 87 °C.
- Epoch 20: 29 pauses, 867 s paused in total, peak 86 °C.
- No emergency stops.

## 5. Exact code changes (uncommitted on `real-s1-training-local`)

| file | change |
|---|---|
| `ml/evaluation/metrics.py` | +191 lines, additive: threshold count tables, P/R from counts, AP_grid, operating point at minimum precision, stratified bootstrap weights |
| `ml/evaluation/real_s1_val.py` | **new**: the full-VAL protocol in §3 |
| `ml/utils/gpu_safety.py`, `configs/gpu_safety.yaml` | **new**: the safety policy and watcher in §4 |
| `ml/data/real/hard_negatives.py` | **new**: dark-window detector `dark_v1` and index validation |
| `ml/data/real/dataset.py` | +`hard_negative_fraction` (default 0.0) and `hard_negative_origins`; adds `meta["draw"]`. At fraction 0 it makes no extra RNG call (tested against a verbatim copy of the old `__getitem__`) |
| `scripts/real_s1_train.py` | `BCEWithDiceLoss(dice_mode)` (A1)<br>`make_safety_watcher`<br>full-VAL evaluation every epoch, resumable mid-VAL<br>`--selection`, `--dice-mode`, `--val-bootstrap`, `--hard-negative-index/-fraction`<br>**`--stop-after-epoch`** (see §6)<br>per-epoch loss-component and sampling logs<br>resume consistency checks<br>git diff and status captured at create |
| `scripts/run_real_s1_supervised.ps1` | rewritten: no `--val-max-scenes 48`, no thermal flags; reads the safety yaml; handles exit 3 with a cooldown; `-Experiment` mandatory; `-ExtraArgs` |
| `scripts/real_s1_eval_checkpoint.py` | **new**: read-only full-VAL evaluation of any saved checkpoint |
| `scripts/build_real_s1_hard_negative_index.py` | **new**: builds the TRAIN-only index and its statistics |
| `scripts/real_s1_freeze_experiment.py` | **new**: sha256 freeze and verify |
| `scripts/real_s1_round1_analysis.py`, `scripts/real_s1_dashboard.py` | inherit the safety config |
| `ml/tests/test_real_s1_round1.py` (**new**, 16 tests), `ml/tests/test_real_s1_foundation.py` | see below |

**Unit tests: `ml/tests` 52 passed, 0 failed** (1 tifffile deprecation warning).

| new test | what it checks |
|---|---|
| 4 × A1 | see §2 |
| threshold counts vs the direct `p ≥ t` rule; operating point reachable and unreachable; bootstrap keeps the class composition; full-VAL summary and selection key | protocol |
| config is conservative and cannot be loosened; watcher pauses, stops in an emergency, treats stale readings as hot; scripts inherit the config; trainer watcher restores the telemetry stage | safety |
| fraction 0 is RNG-identical to the old sampler; hard-negative draws happen only on indexed TRAIN look-alikes; detector finds a dark patch on channel 1 only; index integrity errors | A2 sampling |
| `test_stop_after_epoch_keeps_baseline_lr_schedule` | 12 epochs on a 30-epoch cosine schedule reproduce the baseline `history.csv` LR for epochs 1–12 to 1e-12 |

## 6. Proposed A2 configuration (awaiting your approval)

**The one intended change is sampling.** In each TRAIN look-alike image that has dark windows, a crop is taken from a dark window with probability 0.5; otherwise it is placed uniformly at random, as before.

**Fix found while preparing this.** The cosine LR schedule is sized to `--epochs`. A plain `--epochs 12` run would have decayed the LR to 0 by epoch 12, which would change the learning rate. The run therefore uses `--epochs 30 --stop-after-epoch 12`, so epochs 1–12 get exactly the baseline's LR (0.000997 → 0.000655), and this is unit-tested.

| setting | baseline `full_20261105_slow_seed42` | A2 pilot |
|---|---|---|
| model | U-Net, 2 in-channels, base 32 | same |
| loss | BCE (pos_weight 69.913) + Dice, `per_sample` | **same** (`per_sample`). A1 `positive_only` is ready, but it changes the loss value, so it is kept out of A2 to keep a single variable |
| optimizer / LR / weight decay | AdamW 1e-3, cosine T_max 30, wd 1e-4 | same (T_max 30, ends after epoch 12) |
| batch / accumulation / AMP | 2 / 1 / off | same |
| crops per image / positive_fraction / augmentation | 4 / 0.5 / on | same |
| seed / split / manifest | 42, `adff47a7…`, `504b4965…` | same; the index is checked against the split sha |
| **sampling** | uniform crops in look-alike images | **50 % of look-alike crops from dark windows** (index `6f63fadb…`, detector `dark_v1`, TRAIN only) |
| epochs | 30 scheduled (stopped at 20) | 30 scheduled, **runs 12** |
| validation / selection | Dice@0.5 on 48 scenes | **all 386 scenes**, selection key from §3 |
| pacing | train 100 ms, eval 200 ms, chunk 4, sync 2 | same |
| GPU safety | 95/85 (old) | **86 / 78 / 90 emergency** |

**Expected crop mix per epoch** (analytic; measured per epoch in `logs/sampling_epoch_NN.json`):
- 7,192 crops in total, of which 1,912 come from look-alike images.
- About 892 (12.4 % of all crops) come from dark windows.
- Class shares, empty-crop share (71.3 %) and oil-pixel share (3.69 %) should not change, because look-alike masks are all zeros.

**Data loader and GPU requirements.**

| resource | measured on the baseline |
|---|---|
| data loading | `workers=0`; LRU image cache of 64 (≈ 2.3 GB RAM); median crop load 0.139 s. A2 adds only a list lookup per look-alike crop |
| GPU memory, training | peak 453 MB allocated / 510 MB reserved / 639 MB in nvidia-smi |
| GPU memory, validation | ≈ 1 GB |
| VRAM available | 6 GB (RTX 3060 Laptop) |
| disk per run | 3 checkpoints × 93 MB (≈ 280 MB), plus ~0.3 MB of VAL tables per epoch |

**Expected time:**

| phase | per epoch | basis |
|---|---|---|
| training | 26–42 min | baseline epochs (1,550–2,490 s); GPU was at 68–80 °C at epoch end, so few pauses are expected |
| full VAL | 41–45 min | the two checkpoint evaluations under 86/78 (2,475 s and 2,709 s) |
| **total, 12 epochs** | | **≈ 14–18 h** (estimate, not measured on A2) |

**Checkpoint and resume behaviour.**
- After every training epoch, `checkpoint_preeval.pt` (model, optimizer, scheduler, scaler, history, config; RNG state is not stored) is written before VAL starts. Writes are atomic (temp file then rename).
- During VAL, every scene is appended to `val/epoch_NN_partial.jsonl`. A crash or emergency stop mid-VAL resumes at the next unfinished scene; it does not retrain the epoch.
- After VAL, `checkpoint_last.pt` is written. `checkpoint_best.pt` is written only when the selection key improves, and the payload carries `best_selection_key`.
- On resume, the trainer refuses any change to dice mode, selection, hard-negative index sha, sampling fraction, or stop epoch, and re-checks the manifest and split hashes.
- **Exit 3** means a thermal emergency. The supervisor cools down (≥ 600 s and ≤ 70 °C) and restarts with `--resume`.
- Known limitation, unchanged from the baseline: the dataset RNG is re-seeded from `seed` on restart. A resumed run sees the same crop distribution, but a different crop stream from the one an uninterrupted run would have seen.
- When finished, the run writes `DONE` and `metrics.json` (best epoch's full-VAL summary, `test_evaluated: false`). Freeze it with `real_s1_freeze_experiment.py`.

**How A2 will be judged.**
- Primary: whether global precision ≥ 0.70 becomes reachable, and the recall there.
- If 0.70 is still not reached, the result will say **NOT REACHABLE** with the maximum precision, compared with the baseline's 0.143. No passing result will be manufactured.
- Secondary: AP_grid against 0.1149, and look-alike FPR against 0.190 at a matched threshold.
- Caveat: the baseline's best saved checkpoint is from epoch 14, after A2's 12-epoch window. A2's best epoch (≤ 12) will be compared with it, and that comparison slightly favours the baseline.
- To reach 0.70 globally, look-alike false positives would need to fall by roughly an order of magnitude. A 12-epoch sampling change may well not achieve that.

**Proposed launch** (run from the repo root after approval, ideally after committing this work so `git_commit.txt` matches the code):

```powershell
$env:MARINEX_DATA_ROOT = "C:\Users\veere\marinex_data"
& .\scripts\run_real_s1_supervised.ps1 -Experiment 20261105_a2_hardneg_seed42 -ExtraArgs @(
  "--stop-after-epoch", "12",
  "--hard-negative-index", "C:\Users\veere\marinex_data\processed\hard_negatives\real_s1_v1_lookalike_dark_v1.json",
  "--hard-negative-fraction", "0.5")
```

## 7. Open notes

- **Channel order.** The oil contrast is in channel 1. Inside oil, channel 1 is 4–9 dB below the sea, and its sea level (−18 to −21 dB) looks like co-polarised VV. Channel 0 differs by only ~1 dB. The config calls the stack `VV_VH`, so the order may be reversed. This is **NOT verified** against the source metadata, and it does not affect A2 (the model sees both channels as before).
- **Detector is a crop-placement aid, not a detector.** On full TRAIN it covers 59 % of oil pixels and flags 1.3 % of oil-free windows in oil images. It flags 40.5 % of look-alike windows against 15.7 % of no-oil windows.
