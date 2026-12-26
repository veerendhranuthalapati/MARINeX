# Cascade gates | 27 December 2026

Rules below are the ones executed by `ml/cascade/gates.py` and `scripts/real_s1_cascade.py` for `reports/cascade_2026-12-26/`. Pixel thresholds 0.50 and 0.84 were fixed before cascade scoring. No gate threshold was fit on VAL.

## Hard gate

Rule: if scene oil probability is below the oil threshold, emit an empty mask; otherwise keep the segmenter probability map.

Threshold: 0.12860147655010223.

Source: TRAIN in-sample predictions of the local epoch-5 classifier. Lowest cutoff whose TRAIN look-alike flag rate is ≤ 0.20. This is TRAIN, not TRAIN out-of-fold, and not VAL. Five-fold TRAIN thresholding was not run for the local cascade.

## Soft gate

Rule: multiply every pixel probability by the scene oil probability. Then apply the same pixel threshold as the ungated segmenter.

Threshold: none. Soft gating has no scene cutoff.

Source: not applicable.

## Uncertainty gate

Rule: emit an empty mask only when `max(clean probability, look-alike probability) ≥ 0.80` and oil probability `< 0.20`. Otherwise keep the segmenter map.

Thresholds: reject confidence 0.80 and oil ceiling 0.20.

Source: code defaults in `ml/cascade/gates.py`. These values were not fit on TRAIN out-of-fold predictions and were not fit on VAL.

## VAL disclosure

No hard, soft, or uncertainty gate threshold came from VAL.

The local classifier checkpoint used by the cascade was selected by VAL oil-versus-look-alike AUROC. That is model selection on VAL, not a gate threshold. The local hard-gate cutoff was then fit on TRAIN predictions of that VAL-selected checkpoint.
