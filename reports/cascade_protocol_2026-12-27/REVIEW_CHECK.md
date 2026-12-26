# Review check | S1 VAL scene-filter bounds | 26 December 2026

VAL records only. Source: `experiments/real_s1/copilot_S1_scene_median_seed42/val/best_full_val_scenes.npz` (386 products: 184 oil, 87 look-alike, 115 no-oil). Counts were summed with the same TP/FP/FN definitions as `ml/evaluation/metrics.py` `pixel_metrics_from_counts`. TEST and Part III were not opened. No training ran.

## Threshold table

Perfect scene classification keeps every oil product and zeros every negative product. Recall is unchanged because negative products contain no oil pixels. Precision becomes oil-scene precision.

| Pixel threshold | Global P | Global R | P after perfect scene class | User table |
|---|---:|---:|---:|---|
| 0.50 | 0.181877 | 0.938268 | 0.623201 | matches 18.19 / 93.83 / 62.32 |
| 0.84 | 0.267518 | 0.807194 | 0.830963 | matches 26.75 / 80.72 / 83.10 |
| 0.95 | 0.348252 | 0.622189 | 0.929879 | matches 34.83 / 62.22 / 92.99 |
| 0.96 | 0.370034 | 0.574279 | 0.940853 | matches 37.00 / 57.43 / 94.09 |

At 0.50, look-alike pixel FPR is 0.204375 and 87/87 look-alike scenes are flagged. At the saved report threshold 0.96, global P/R match `metrics.json` L2952–L3008.

## 80/80 scene-filter bounds on the existing S1 checkpoint

At threshold 0.50, rejecting every negative product and keeping every oil product yields P 0.623201 and R 0.938268. An ideal selector that may also drop oil products, including a fractional product, and that maximises precision subject to recall ≥ 0.80, reaches P **0.769907**. That is below 0.80. Existing S1 at 0.50 cannot meet 80/80 by scene filtering alone. A new segmenter could change this limit.

At threshold 0.84, keeping every oil product already gives R 0.807194. Perfect rejection of negative products gives P 0.830963, so 80/80 is reachable if classification is perfect. Reaching P ≥ 0.80 while retaining every oil product requires leaving at most 836829.25 negative false-positive pixels, which means rejecting **0.981624** of the 45539528 negative FP pixels.

Dice 0.80 and IoU 2/3 follow from P = R = 0.80.

## A1b baseline

`experiments/runs_new/screen_2026-12-25/A1b/result.json` and `metrics.csv` store AP, scene AUROC and look-alike FPR. They do not store precision or recall, and the run folder has no scene count table. A1b P/R remain **NOT YET MEASURED**. Recovery needs VAL inference on `epoch_007/best.pt`.

## Feature and cue notes

Cached REAL_S1 inputs are Sigma0 dB (`ml/data/real/channel_meta.py` L13–L15; clip `[-50, 10]`). The log-ratio of linear backscatter is `VH_dB - VV_dB`. Dividing the two dB channels is not that ratio.

Channel-statistic VAL product AUROC oil vs look-alike is 0.936282 (`reports/data_audit_2026-12-26/DATA_AUDIT.md` L22). The audit states that this does not establish whether a segmentation model used the cue (L28).
