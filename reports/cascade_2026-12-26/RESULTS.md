# REAL_S1 staged cascade results | 26 December 2026

VAL only. TEST and Part III were not opened. Cooling work was skipped. GPU thermal stops forced some VAL passes onto CPU. Numbers below come from the runs in this folder and `experiments/runs_new/cascade_2026-12-26/`.

## A1b baseline recovered

Checkpoint: `experiments/runs_new/screen_2026-12-25/A1b/epoch_007/best.pt`.

| Threshold | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| 0.50 | 0.2364 | 0.5771 | 0.3355 | 0.2015 |
| 0.84 | 0.6837 | 0.3159 | 0.4321 | 0.2756 |

Mean-score oil vs look-alike AUROC is 0.1817, matching the screen record.

## Scene scores, no training

| Segmenter | Mean oil/look AUROC | Top 1% | Connected region |
|---|---:|---:|---:|
| S1 | 0.0966 | 0.4763 | 0.2016 |
| A1b | 0.1817 | 0.5607 | 0.5094 |

S1 pixel P/R at 0.50 and 0.84 match the saved count table. Top-1% ranking is better than mean pooling on both checkpoints. S1 top-1% AUROC is still below 0.50.

## Classifier

VH+VV `OilLookalikeClassifier`, 6 epochs, seed 42. Throughput after preload: 17.7 steps/s, estimated 25.4 s/epoch on GPU. Best VAL oil vs look-alike AUROC 0.9521 at epoch 5. TRAIN oil threshold 0.1286, TRAIN look-alike flag rate 0.1987, TRAIN oil recall 0.9271.

VAL argmax confusion, rows clean/oil/look-alike:

```
113  1  1
 21 152 11
 31  6 50
```

VAL oil recall at the TRAIN threshold is 0.9239. VAL look-alike flag rate at that threshold is 0.1839.

## Cascade with existing segmenters

Hard gate uses the TRAIN oil threshold. Soft gate multiplies pixel probability by scene oil probability. Uncertainty gate rejects only if clean or look-alike probability ≥ 0.80 and oil probability < 0.20.

## Gate rules and threshold sources

Hard gate: if scene oil probability is below 0.12860147655010223, emit an empty mask; otherwise keep the segmenter map. That cutoff came from TRAIN in-sample predictions of the local epoch-5 classifier, using the lowest threshold with TRAIN look-alike flag rate ≤ 0.20. It was not fit on TRAIN out-of-fold predictions and was not fit on VAL.

Soft gate: multiply every pixel probability by the scene oil probability. Soft gating has no scene threshold.

Uncertainty gate: emit an empty mask only when max(clean probability, look-alike probability) ≥ 0.80 and oil probability < 0.20. Those two values are code defaults. They were not fit on TRAIN out-of-fold predictions and were not fit on VAL.

No hard, soft, or uncertainty gate threshold came from VAL. The local classifier checkpoint used here was selected by VAL oil-versus-look-alike AUROC. That is model selection on VAL, not a gate threshold. Full gate notes: `reports/cascade_precheck_2026-12-27/GATES.md`.

### A1b

| Gate | P/R at 0.50 | P/R at 0.84 |
|---|---|---|
| none | 0.2364 / 0.5771 | 0.6837 / 0.3159 |
| hard | 0.7930 / 0.5513 | 0.8956 / 0.3084 |
| soft | 0.9140 / 0.4709 | 0.9411 / 0.1962 |
| uncertainty | 0.3029 / 0.5764 | 0.7433 / 0.3156 |

Hard gate at 0.50 raises precision by 0.5566 and lowers recall by 0.0258. That meets the +0.05 / −0.05 progress bar. 80/80 is not reached.

### S1

| Gate | P/R at 0.50 | P/R at 0.84 |
|---|---|---|
| none | 0.1819 / 0.9383 | 0.2675 / 0.8072 |
| hard | 0.4488 / 0.8806 | 0.6175 / 0.7568 |
| soft | 0.6355 / 0.8106 | 0.8515 / 0.4582 |
| uncertainty | 0.2220 / 0.9339 | 0.3302 / 0.8056 |

Soft gate at 0.50 raises precision by 0.4536 and lowers recall by 0.1277. Hard gate at 0.50 raises precision by 0.2669 and lowers recall by 0.0577.

## Not done

Oil-only U-Net retraining was not started. Feature modes other than VH+VV were implemented and not trained. Five-fold thresholding was not run. Official selection is unchanged.
