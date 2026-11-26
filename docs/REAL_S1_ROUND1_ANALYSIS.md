# REAL_S1 Round 1 — verified diagnosis and ablation plan

Experiment analysed: `full_20261105_slow_seed42` (U-Net base 32, VV+VH, tile 256, batch 2,
4 crops/image, positive_fraction 0.5, AdamW lr 1e-3, pos_weight 69.91, best checkpoint
epoch 14 selected on 48-scene VAL Dice @0.5). The experiment directory was only read.

Every number below comes from code that ran on 2026-11-05:

| Source | Produced by | What it measured |
|---|---|---|
| `reports/real_s1_round1/crops_full_20261105_slow_seed42.csv` | `scripts/real_s1_round1_analysis.py crops` | one full training epoch of the real sampler + augmentation (7192 crops), loss terms and logit-gradients per crop, best and last checkpoints |
| `reports/real_s1_round1/val_full_full_20261105_slow_seed42.json` | `... val` | all 386 VAL scenes, best checkpoint, per-scene confusion counts at 21 thresholds, connected-component counts, reliability bins |
| `reports/real_s1_round1/probe_batch_thermal.json` | `... probe` | CUDA peak memory, throughput, power and temperature for batch 2/4/8/16 |
| `reports/real_s1_round1/summary.json` | `scripts/real_s1_round1_summarize.py` | all aggregates quoted here (metrics via `ml/evaluation/metrics.py`) |

Faithfulness check: on the trainer's 48-scene subset at threshold 0.65 the recomputed counts
equal the trainer's recorded counts exactly (TP 2,696,786 · FP 12,077,733 · FN 1,401,000).

TEST and LOCKED_TEST were not touched. Everything here is VAL or TRAIN.

---

## 1. The empty-mask Dice term, with the exact implementation

`scripts/real_s1_train.py:87-93`:

```
bce  = BCEWithLogits(pos_weight=w)(logits, y)              # mean over all B·N pixels
r_s  = (2·I_s + ε) / (S_s + G_s + ε),  ε = 1e-6             # I=Σp·y, S=Σp, G=Σy, per crop
loss = bce + 1 − (1/B)·Σ_s r_s
```

For a crop with an empty mask, G = I = 0, so r_s = ε/(S_s + ε) and that crop adds
(1/B)·S_s/(S_s + ε) to the loss. Its gradient is ∂r_s/∂p_i = −ε/(S_s+ε)², which vanishes for
any realistic S_s.

Measured over the full epoch (7192 crops):

| | best (ep 14) | last (ep 20) |
|---|---|---|
| Empty-mask crops | **71.33 %** (all lookalike, all no_oil, 39.4 % of oil crops) | same sampler |
| Dice value on empty crops | 1.0000 for 100 % of them | 1.0000 |
| S on empty crops (sum of probs), p1 / p50 | 474 / 4,639 | 354 / 3,477 |
| Mean total loss | 1.4485 | 1.3756 |
| ↳ weighted BCE | 0.5915 | 0.5247 |
| ↳ Dice from **empty** crops | **0.7133 (49.2 % of total)** | 0.7133 (51.9 %) |
| ↳ Dice from positive crops | 0.1437 | 0.1377 |
| Median ‖∂Dice/∂logits‖, empty crops | 4.5e-13 | 6.5e-13 |
| Median ‖∂BCE/∂logits‖, empty crops | 2.7e-4 | 2.1e-4 |
| Dice on positive crops (mean 1−r) | 0.501 | 0.480 |

So:
- **The empty-crop Dice is a constant that equals the empty-crop fraction (0.7133).** It is
  about half the reported training loss, carries a gradient nine orders of magnitude below the
  BCE gradient, and does not change during training.
- **With this sampler, the reported training loss cannot go below about 0.713, however good
  the model is.** A "loss < 0.5" target is mathematically unreachable with this loss, and a
  falling or flat loss says nothing about precision or recall.
- **The constant does no harm to learning,** because it has no gradient. It does make the
  loss unreadable. Removing it changes the logged number, not the optimisation.
- The VAL loss (`_raster_loss`: unweighted BCE plus per-tile Dice at batch 1) is a different
  quantity. For reference, unweighted BCE + Dice on the training crops is 1.1475.

## 2. Three fixes compared on the same predictions

Each alternative was evaluated on the best checkpoint's actual per-crop outputs.

| Option | Value on this epoch | What it does to the gradient | Trade-offs |
|---|---|---|---|
| **Batch-level Dice** (sum I, S, G over the batch) | B=2: 0.795, **50.9 % of batches all-empty**; B=8: 0.715 (5.7 % all-empty); B=16: 0.702 (0.2 %) | Mixed batches: FP on empty crops enters S and is penalised. All-empty batches: still a constant. | At the current B=2, half the batches keep the dead constant. It only works at B≥8, which couples the loss to batch size, BatchNorm statistics and effective learning rate. Thermal/IO constraints make that a separate change (§6), so this can't be changed alone. |
| **Dice on positive crops only, BCE on all** | 0.247 per batch (0.501 mean over positive crops) | Normalised as Σ_pos(1−r_s)/B, it is **gradient-identical** to the current loss. Normalised as mean over positive crops, it up-weights Dice on batches with one positive crop (×2 at B=2). | Removes the constant without changing learning, if normalised by B. It adds nothing against false positives on empty crops; that stays BCE-only, and false positives on look-alikes are the main failure (§5). |
| **Explicit empty-mask term**, e.g. λ·mean(p) on empty crops | soft-FP term 0.150 on empty crops (0.251 overall) | Gives every negative pixel on empty crops a gradient λ/N, i.e. new pressure against false positives. | Directly targets the measured failure. But it is a new hyperparameter (λ) that also shifts the operating point, so it interacts with pos_weight and can suppress thin or faint slicks. It is a model change, not a bug fix. |

**Recommendation: use positive-only Dice, normalised by B,** as the loss definition from now on.
- It makes the loss interpretable without changing learning dynamics, so it can be verified
  with a unit test (gradient equality on a mixed batch) rather than a training run.
- Run "explicit empty-crop FP pressure" as its own ablation (A3 below), against hard-negative
  sampling (A2). Both target look-alike false positives, from different directions.
- Reject batch Dice for now. It doesn't fix B=2, and moving to B≥8 is confounded.

## 3. pos_weight vs. the prevalence actually sampled

`_compute_pos_weight` takes 69.91 = (1 − 0.0141)/0.0141 from the source masks. The sampled
distribution is different:

| | value |
|---|---|
| Positive-pixel prevalence after sampler + augmentation (7192 crops) | **3.687 %** |
| Same, before augmentation | 3.687 % (flip/rotation keeps counts; verified equal) |
| Training run's own `positive_fraction` log, 20 epochs | mean 3.76 % (range 3.64–3.97 %) |
| Implied neg/pos ratio | **26.1** |
| pos_weight used | 69.9 = **2.68×** the sampled ratio |
| Prevalence: positive-window draws / uniform draws | 12.39 % (1706 crops) / 0.98 % (5486 crops) |
| Share of weighted-BCE mass on positive pixels (best ckpt) | 51.6 % |

The positive-window sampler (positive_fraction 0.5 on oil images) already raises prevalence
about 2.6×. pos_weight was set as if it had not, so positives are effectively counted twice.

## 4. How pos_weight affects calibration and the PR trade-off

**Theory.** The Bayes-optimal output of weighted BCE is q = wπ/(wπ + 1 − π), a logit shift of
log w = 4.25 nats. The train→VAL prior shift (3.687 % → 1.375 %) adds another 1.01 nats, for
K = 192. If the network were the pixelwise Bayes classifier:
- model 0.5 would mean calibrated ≈ 0.5 %
- model 0.8 would mean ≈ 2.0 %
- model 0.97 would mean ≈ 14 %

A monotone shift like this moves which threshold gives a given precision. It does not change
the PR curve. In practice, re-weighting also changes what the network spends capacity on, so
the curve itself can move; only an experiment shows which way.

**Measured on VAL (386 scenes, reliability bins):**

| Model prob bin | oil scenes: observed oil frequency | lookalike scenes | no_oil scenes |
|---|---|---|---|
| 0.20–0.25 | 0.128 | 0 (8.2 M px) | 0 (1.3 M px) |
| 0.45–0.50 | 0.302 | 0 (4.0 M px) | 0 (0.27 M px) |
| 0.65–0.70 | 0.495 | 0 (3.9 M px) | 0 (0.20 M px) |
| 0.80–0.85 | 0.705 | 0 (7.1 M px) | 0 (0.33 M px) |
| 0.95–1.00 | 0.957 | 0 (**26.7 M px**) | 0 (1.3 M px) |

ECE: oil 0.025 · no_oil 0.031 · lookalike 0.254 · pooled 0.078.

The theoretical 5.3-nat shift **is not what happened.**
- Inside oil scenes the model is only mildly over-confident, about 0.7 nats: 0.47 → 0.30,
  0.83 → 0.71, 0.97 → 0.96.
- Pooled miscalibration is driven almost entirely by look-alike pixels. In the 0.95–1.00 bin,
  look-alike pixels outnumber oil pixels 26.7 M to 4.8 M.
- Per-crop Dice and limited capacity push outputs to the extremes, which overrides the
  weighted-BCE optimum.

**Consequence:** lowering pos_weight to ~26 should move the operating point a little. Raising
the threshold shows what that does: precision on oil scenes goes from 0.73 to 0.81 as the
threshold goes from 0.5 to 0.65. But pos_weight won't fix the global-precision gap, which is
look-alike confusion. pos_weight is a lower-priority ablation (A4). Thresholds must be
re-selected on VAL after any pos_weight change, and probability calibration (temperature or
isotonic) should be fit on VAL only if calibrated probabilities are needed downstream.

## 5. The validation protocol, verified

As implemented:
- Per-epoch VAL uses **48 of 386 scenes** (`_pick_val_subset`; 23 oil / 14 no_oil / 11
  lookalike), at threshold 0.5.
- **The checkpoint is selected on that same 48-scene Dice @0.5, and the 0.65 threshold was
  then scanned on those same 48 scenes.** Selection and threshold share one small sample.
- PR-AUC and ROC-AUC use a random 500k-pixel subsample (`compute_pixel_metrics`).
- No object-level, image-level or per-class false-positive metrics were reported.

**Best checkpoint (epoch 14): all 386 scenes vs. the 48-scene subset**

| @ threshold | Metric | all 386 | subset 48 |
|---|---|---|---|
| 0.5 | Global pixel P / R / Dice | 0.127 / 0.624 / 0.212 | 0.169 / 0.740 / 0.275 |
| 0.65 | Global pixel P / R / Dice | 0.134 / 0.562 / 0.216 | 0.183 / 0.658 / 0.286 |
| 0.5 | Oil-scene P / R / Dice | 0.728 / 0.624 / 0.672 | 0.736 / 0.740 / 0.738 |
| 0.65 | Oil-scene P / R / Dice | 0.806 / 0.562 / 0.662 | 0.861 / 0.658 / 0.746 |
| 0.5 | no_oil pixel FPR | 1.13 % | 0.00 % |
| 0.5 | lookalike pixel FPR | **23.2 %** | 30.0 % |
| 0.5 | Share of all FP from lookalike / no_oil / oil scenes | **88.8 %** / 5.7 % / 5.5 % | 92.7 % / 0 % / 7.3 % |
| 0.65 | Object recall / precision (min area 100 px, hit matching) | 0.179 / 0.170 | 0.204 / 0.213 |
| 0.65 | Scenes flagged, area ≥ 100 (oil / no_oil / lookalike) | 90.2 % / 6.1 % / **88.5 %** | 95.7 % / 0 % / 100 % |
| — | GT positive fraction | 1.375 % | 2.035 % |

Findings:
- **The 48-scene subset is optimistic.** It has a higher GT fraction and its 14 no_oil scenes
  happen to have zero false positives. Recall drops by about 0.10 on the full VAL.
- **No threshold reaches global pixel precision 0.7 on all 386 scenes.** The maximum is 0.143,
  at 0.9. The precision ≥ 0.7 operating points exist only inside oil scenes, best at 0.5:
  P 0.728 / R 0.624.
- **No threshold gives oil-scene P ≥ 0.7 with R > 0.8.** R 0.78 comes with P 0.40, at
  threshold 0.15.
- **False positives are a look-alike problem.** 88–90 % of false-positive pixels and 88 % of
  look-alike scenes are flagged.
- Object recall is low (0.09–0.38 across thresholds 0.3–0.9 and minimum area 1 or 100 px) against 7,113 GT
  components. The pixel metrics are carried by the large slicks.

## 6. CUDA memory and thermals, measured

GPU: RTX 3060 Laptop, 6144 MiB. Each probe ran 90 s of real training steps (U-Net, AdamW,
BCE+Dice), starting from ≤ 66–77 °C.

| batch | paced | samples/s | GPU ms/sample | torch peak alloc / reserved (MB) | nvidia-smi peak (MB) | avg W | T max °C | J/sample |
|---|---|---|---|---|---|---|---|---|
| 2 | no | 19.0 | 52.5 | 453 / 510 | 639 | 49.5 | 90 | 2.60 |
| 4 | no | 31.4 | 31.9 | 812 / 884 | 1013 | 57.9 | 89 | 1.85 |
| 8 | no | 32.7 | 30.6 | 1531 / 1700 | 1829 | 57.7 | 89 | 1.76 |
| 16 | no | 32.3 | 30.9 | 2970 / 3358 | 3487 | 58.6 | 89 | 1.81 |
| 2 | 100 ms | 13.9 | 21.7 | 453 / 510 | 639 | 37.8 | 79 | 2.72 |
| 4 | 100 ms | 23.2 | 17.9 | 812 / 884 | 1013 | 54.8 | 89 | 2.36 |
| 8 | 100 ms | 31.0 | 19.7 | 1531 / 1700 | 1829 | 59.0 | 90 | 1.91 |
| 16 | 100 ms | 33.0 | 24.0 | 2970 / 3358 | 3487 | 57.9 | 90 | 1.75 |

- **Memory.** The trainer's telemetry (`cuda_alloc_peak` ≈ 99 MB) under-reports by about 4.6×,
  because it samples after the optimizer step. The true batch-2 peak is 453 MB allocated.
  Batch 16 fits (3.5 GB of 6 GB) with no AMP.
- **Throughput saturates at batch 4.** Batches 8 and 16 add 4 % at most.
- **Larger batches do not run cooler.** Every unpaced batch size reached 89–90 °C within 90 s;
  power plateaus at about 58 W from batch 4 up. Larger batches use about 30 % less energy per
  sample than batch 2 (1.8 vs 2.6 J), so less total heat per epoch, but the temperature
  ceiling is the same. Only pacing at batch 2 kept the peak at 79 °C, and that is the cost of
  slowness. The 386-scene VAL pass hit the 95 °C pause 29 times (481 s paused).
- **Real training is IO-bound, not GPU-bound.** Median crop load is 0.139 s with workers=0,
  about 1000 s of loading per 7192-crop epoch, against about 380 s of GPU at batch 2. A larger
  batch would mainly shorten GPU time that the loader is already waiting on.
- Changing batch size also changes BatchNorm statistics and effective step size. It is a
  model change, not a free thermal knob.

## 7. Image-level gate: upper bound and recall cost

Measured on all 386 scenes; non-oil = 202 scenes.

| threshold | no gate P / R | **perfect gate** P / R | max non-oil pass rate for P ≥ 0.7 (if FP were uniform) |
|---|---|---|---|
| 0.5 | 0.127 / 0.624 | **0.728 / 0.624** | 0.85 % (≈ 2 of 202 scenes) |
| 0.65 | 0.134 / 0.562 | **0.806 / 0.562** | 3.0 % |
| 0.8 | 0.139 / 0.473 | **0.878 / 0.473** | 4.8 % |

- **A gate removes false positives; it cannot add true positives.** Its ceiling is the
  segmenter's own oil-scene precision and recall. At best it lifts global precision to
  0.73–0.88, and recall stays ≤ 0.624 at 0.5. **Recall > 0.8 is not reachable through a
  gate:** the segmenter itself needs to improve on oil scenes.
- **False positives are concentrated.** The top 10 % of non-oil scenes hold 68–77 % of the
  non-oil false positives, and 46–53 % of non-oil scenes have any false positive. A gate
  doesn't need to be perfect everywhere, but it must reject exactly the hard look-alikes, the
  scenes that are hardest to classify.
- **Gate false negatives remove recall as whole scenes.** Recall at 0.5 if the gate misses a
  fraction m of oil scenes:

  | m | random misses | worst case (misses the largest-TP scenes) | misses only the smallest slicks |
  |---|---|---|---|
  | 5 % | 0.593 | 0.421 | 0.622 |
  | 10 % | 0.562 | 0.326 | 0.618 |
  | 20 % | 0.499 | 0.212 | 0.605 |

  A gate correlated with slick size costs little pixel recall, but costs object recall for
  small spills. A gate that misses large faint slicks is catastrophic.
- **A gate that reuses the segmenter's own output is useless.** A gate scoring scenes by the
  99.9th-percentile of the segmentation probability has scene AUC 0.72, and 0.735 using the
  max probability. That is in-sample on VAL, so optimistic. At a 5 % oil-scene miss rate it
  passes 58 % of non-oil scenes and changes precision by 0.000, because the scenes it rejects
  have no false positives above threshold anyway. A useful gate has to be an independently
  trained classifier, trained on TRAIN with thresholds set on VAL.

---

## Revised experimental plan: controlled ablations

**Ground rules**
- Change one major variable per run, comparing against the immediately preceding accepted
  baseline.
- Use seed 42 for every comparison run. The final candidate and baseline get a second seed
  (43) before any conclusion.
- Thresholds and calibration are fit on VAL only. TEST is evaluated once, at the end, and
  LOCKED_TEST (Part III) never.
- Pilots run 12 epochs with the current schedule. The best checkpoint landed at epoch 14 with
  patience 6. Only the winner gets a full run.

**Primary evaluation (A0 protocol, applied to every run from now on)**
- Full 386-scene VAL at the end of each pilot. Per-epoch selection stays on a fixed VAL
  subset, enlarged and stratified, and logged as such.
- Report all four metric families every time:
  1. Global pixel P/R/Dice.
  2. Oil-scene P/R/Dice.
  3. no_oil and lookalike pixel FPR, plus scene-flag rate at area ≥ 100.
  4. Object recall/precision.
- The headline number is **global recall at the VAL threshold where global precision ≥ 0.7**,
  or "not reachable" plus the maximum global precision.
- Add scene-bootstrap 95 % CIs: PENDING EXPERIMENT (not computed yet). Treat differences
  smaller than about 0.02 as noise until then.
- Training loss is logged for diagnostics only and is **not an acceptance criterion**.

| ID | Single variable changed | Hypothesis | Main readout | Cost / prerequisite |
|---|---|---|---|---|
| **B0** | none: current best checkpoint under the A0 protocol | baseline | done in this document | measured |
| **A1** | Dice restricted to positive crops, normalised by B | identical learning, loss becomes readable | unit test: gradient equality on a mixed batch; no training run needed | code + test only |
| **A2** | hard-negative sampling: raise the look-alike crop share and draw look-alike crops from their darkest windows (mined on TRAIN) | lookalike FPR (currently 23 %) falls without hurting oil-scene recall | lookalike pixel FPR, scene-flag rate, max global precision | 1 pilot |
| **A3** | explicit empty-crop FP term λ·mean(p), λ ∈ {0.5, 1} | alternative route to A2 | same as A2; plus small-slick object recall (risk of suppressing faint slicks) | 2 pilots |
| **A4** | pos_weight 69.9 → 26 (the sampled neg/pos ratio) | operating point shifts, PR curve roughly unchanged (expected from §4) | PR-AUC on full VAL; re-selected threshold | 1 pilot |
| **A5** | data-loader workers 0 → 2, then batch 2 → 4 with scaled LR, as two separate runs | workers: same distribution, faster wall-clock; batch: ≈ 30 % less energy per sample | prevalence and empty-fraction match §3 (workers); metrics vs. accepted baseline (batch) | measure the workers change first; batch only if the IO bottleneck is removed |
| **A6** | independent image-level classifier gate, trained on TRAIN | global precision approaches the perfect-gate bound (§7) | global P/R with gate; gate miss rate on oil scenes, broken down by slick size | after the segmenter is fixed |
| **A7** | ImageNet-pretrained encoder | raises oil-scene recall, which §7 shows no gate or threshold can fix | oil-scene R at P ≥ 0.7, object recall | needs your OK to download ~85 MB of weights |

Order: A1 → A2 vs A3 (keep the better one) → A4 → A5 → A7 → A6. A6 comes last because a gate
should be fit to the final segmenter's failure modes.
