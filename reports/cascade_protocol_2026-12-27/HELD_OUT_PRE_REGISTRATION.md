# Held-out pre-registration | 27 December 2026

Written before any held-out scoring. VAL was not rescored. TEST and Zenodo Part III stay locked. No training. No GPU.

This file freezes the next held-out check. It does not reopen `reports/cascade_2026-12-26/` scoring rules.

## Frozen objects

- Classifier: local cascade `OilLookalikeClassifier`, VH+VV, epoch 5, `experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/checkpoint_best.pt`
- Segmenter, if a later cascade held-out is approved: A1b `experiments/runs_new/screen_2026-12-25/A1b/epoch_007/best.pt`
- Gate type: hard
- Threshold source: TRAIN in-sample oil cutoff 0.12860147655010223 from that classifier. Not VAL. Not TRAIN out-of-fold.
- Pixel threshold, if a cascade mask is later scored: 0.50
- Held-out partition: GulfOilSAR group G02 in `reports/cascade_precheck_2026-12-27/groups_split_freeze.json`
- Development scores already written under `reports/cascade_precheck_2026-12-27/` are not reused to change these rules

## Primary metric

Oil versus look-alike AUROC of class-1 probability on pure 2,048 windows from the held-out product, with a 95% bootstrap interval resampled by product. If the held-out group has one product, the interval is still computed by window resampling only as a secondary note; the primary pass rule then uses the point AUROC.

## Pass / fail

Pass: held-out oil versus look-alike AUROC > 0.50, and the product-bootstrap CI lower bound > 0.50 when more than one held-out product exists.

Fail: AUROC ≤ 0.50, or CI lower bound ≤ 0.50 when more than one held-out product exists.

Inconclusive: the held-out product has no pure oil window or no pure look-alike window after the same exclusion and purity rules used on development.

## Locked sets

REAL_S1 TEST and Zenodo Part III 13761290 are not part of this held-out check. They stay closed until a separate explicit approval.

## Non-goals

Do not change the gate, threshold, window size, purity rule, or classifier after seeing held-out scores. Do not score VAL again under changed rules.
