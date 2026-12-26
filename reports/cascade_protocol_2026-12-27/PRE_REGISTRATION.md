# REAL_S1 V1 staged cascade pre-registration | 26 December 2026

This revision supersedes the 27 December draft in this folder. It adopts the staged review: recover missing metrics, test scene aggregation, train a classifier, combine that classifier with existing segmenters, and only then decide whether to retrain segmentation. Official selection stays `docs/REAL_S1_OFFICIAL_MODEL_SELECTION.md` L5–L9. TEST and Part III stay locked.

## Summary

The cascade remains the next architecture: a three-class scene decision, then segmentation only where oil remains plausible. The first cascade uses the existing S1 and A1b segmenters. A new oil-only U-Net is trained only after that combination is measured. Hard rejection of every non-oil scene is one arm, not the default. Remaining screen budget is 12.26261 h, and A1b already used 12.17408 h with 5251 thermal pauses, so cooling is checked before any long GPU job. Unfinished screen arms A2–C3 stay deferred.

## 1. Question and hypothesis

Question: can a scene classifier plus an existing REAL_S1 segmenter raise VAL global precision while keeping recall usable?

Hypothesis, fixed before cascade scoring: on VAL, combining a three-class classifier with S1 or A1b will raise global precision versus the same segmenter alone, with recall loss no larger than 0.05 at the reported pixel threshold.

Null: precision gain < 0.05, or recall loss > 0.05, or oil vs look-alike AUROC ≤ 0.50.

A +0.05 precision gain with recall loss ≤ 0.05 is experimental progress only. The internal target remains global P ≥ 0.80, R ≥ 0.80, Dice ≥ 0.80, IoU ≥ 2/3, with look-alike false positives reduced and small-slick recall measured separately.

## 2. Why threshold 0.50 is not the only operating point

Saved S1 VAL counts, all 386 products (`REVIEW_CHECK.md`):

| Threshold | Global P | Global R | P if every negative product is rejected |
|---|---:|---:|---:|
| 0.50 | 0.1819 | 0.9383 | 0.6232 |
| 0.84 | 0.2675 | 0.8072 | 0.8310 |
| 0.95 | 0.3483 | 0.6222 | 0.9299 |
| 0.96 | 0.3700 | 0.5743 | 0.9409 |

At 0.50, even an ideal scene filter that may drop oil products cannot exceed P 0.7699 while keeping R ≥ 0.80. At 0.84, 80/80 is possible with this checkpoint only if about 98.16% of negative-product FP pixels are removed and every oil product is kept. Report 0.50 and 0.84 for every cascade arm. Max-Dice is reported separately and is not the win rule.

## 3. Order

Shared inputs: REAL_S1_V1 cache, TRAIN 1798 and VAL 386, channels `[VH, VV]`, clip `[-50, 10]`, seed 42. No TEST, no Part III, no GulfOilSAR.

| Step | Work | Training |
|---|---|---|
| 0 | Confirm cooling and one-job GPU availability | none |
| 1 | Recover A1b VAL P/R from `epoch_007/best.pt`. S1 P/R already exist in saved counts | VAL inference only |
| 2 | Compare scene scores on existing S1 and A1b maps: mean probability, mean of top 1% pixels, largest connected region | VAL inference only |
| 3 | Benchmark classifier throughput on a short TRAIN/VAL pass, then train one three-class scene classifier | measured, then one fit |
| 4 | Combine the classifier with existing S1 and A1b under hard, soft, and uncertainty gates | VAL scoring of frozen models |
| 5 | Train oil-only U-Net with `pos_weight=1` only if step 4 leaves a measured segmentation gap | one fit, after step 4 |

Defer SegFormer, supervised contrastive pretraining, foundation models, Focal/Tversky sweeps, look-alike empty-target retraining, dual-pol wind fusion, and unfinished screen arms.

## 4. Classifier and features

Stage 1 is a three-class head: oil, look-alike, clean sea. Labels come from the source archive. `OilLookalikeClassifier` may be built with `in_channels=2`; the default of 3 stays unchanged. M2/A4 scene heads may be reused the same way. A4 pixel maps are not oil masks.

Inputs already in dB. Candidate features, tested individually after the VH+VV baseline: `VH_dB - VV_dB`; local standard deviation; local contrast. Gradient magnitude and multi-scale texture are later. Wind is later and needs recovered geolocation. Full polarimetric features cannot be reconstructed from the two cached intensity channels.

Do not claim that the current segmenter ignores the 0.936 channel-stat cue. A new classifier can learn the same archive shortcut. Archive confound remains: oil only in 8346860, negatives only in 8253899 (`DATA_AUDIT.md` L10–L16).

Five-fold TRAIN out-of-fold thresholding is allowed only after the throughput benchmark shows that five fits plus a final fit fit the remaining hours. Until then, fit one classifier on TRAIN and choose the scene threshold on TRAIN predictions, not VAL. VAL is not used to fit the threshold.

## 5. Gates

A rejected oil scene loses every true oil pixel in that scene. Compare three gates on the same classifier and the same frozen segmenter:

- Hard gate: if the scene is not oil above a TRAIN-fitted threshold, emit an empty mask.
- Soft gate: multiply or otherwise combine scene oil probability with pixel probabilities before thresholding.
- Uncertainty gate: reject only high-confidence look-alike or clean-sea scenes; send uncertain scenes to the segmenter.

Uncertainty routing is the preferred operational candidate because a missed spill blocks the downstream investigation. The winner is chosen on VAL after all three gates are scored. No gate is frozen from TEST.

## 6. Metrics

Report on all 386 VAL products, and again excluding products with invalid fraction > 10%: global P/R/F1/Dice/IoU at 0.50 and 0.84; oil-scene metrics; look-alike and no-oil pixel FPR and scene flag rates; oil vs look-alike AUROC; oil vs all-negative AUROC; scene confusion matrix; object P/R/F1 with min area 100 px; small-slick recall on oil products with positive fraction below the VAL median; product-bootstrap 95% CIs.

Step 4 wins over the ungated segmenter only if precision rises by at least 0.05 and recall falls by at most 0.05 at the same pixel threshold, oil vs look-alike AUROC > 0.50, and look-alike scene flag rate falls. Meeting 80/80 is a separate target and is not required to continue to step 5.

If classifier VAL oil vs look-alike AUROC ≤ 0.70, stop before step 5.

## 7. Cost, cooling, TEST

Estimates in the previous draft, including 3.0 h for classification and a 5-fold schedule, are withdrawn until measured. Count elapsed GPU time including pauses. Cap this protocol at the remaining 12.26261 h. Pause at 86 C, resume below 80 C, stop at 95 C. One GPU job. Stop if free disk < 5 GiB, OOM, or nonfinite loss.

After VAL ranking, freeze one arm and its thresholds. TEST is evaluated once, only after explicit user approval, and only for that arm.

## 8. Confounds kept from the previous draft

Zero-fill double reporting. Duplicate TRAIN pair `R8346860_oil_00356.tif` / `R8346860_oil_00357.tif` stays in TRAIN. GulfOilSAR unused unless approved. Literature numbers remain research references until evaluation conditions match. Published figures were not re-verified online in this revision.

## Unverified items

A1b P/R. Classifier throughput. Whether S1/A1b probability maps can be reconstructed without a full VAL pass. Solution brief still missing. Solberg full text unread. GulfOilSAR footprints unread.
