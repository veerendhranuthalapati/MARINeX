# GulfOilSAR source-controlled confound check | 27 December 2026

CPU only. No training. The local cascade classifier was scored. VAL was not rescored. TEST and Part III were not opened. Held-out group G02 was not scored.

## Design

Shared 2022 GulfOilSAR products: 65. The 41 same-product conflicting pairs were excluded by matching GeoPackage geometry digests within source. Remaining polygons: 1,062 oil and 32,321 look-alike on the shared products after the earlier shared-only count of 1,064 / 32,364, then development scoring used G01 only.

Groups were frozen before any SAFE raster decode or classifier score. Grouping unions products that share an absolute orbit or a 1-degree geographic block of remaining polygon centroids. That produced two groups: G01 with 64 products and G02 with 1 product. The split rule, frozen first, holds out the smallest group. Development is G01. Comparison remained viable: G01 still has matched oil and look-alike acquisitions.

Within each development product, equal-size 2,048 windows were kept only when the window did not intersect the other class. Oil and look-alike windows were sampled to equal counts per product. SAFE DN was converted with the ESA sigmaNought LUT to Sigma0 dB, invalid DN set to 0 dB, then clipped to [-50, 10]. The local VH+VV epoch-5 classifier scored class-1 oil probability. Bootstrap 95% intervals resampled products with replacement, 2,000 draws, seed 42.

## Result

Development products with a pure oil/look-alike pair: 53. Windows: 1,286, with 643 oil and 643 look-alike. Eleven development products had no pure pair and were skipped.

Oil versus look-alike AUROC: 0.9234. Product-bootstrap 95% CI: 0.8678 to 0.9613.

The classifier still separates oil from look-alikes on this source-controlled subset. The interval stays above 0.50.

## Limits

G02 remains unscored. Geographic grouping collapsed almost the whole Gulf into one development group, so the held-out group is a single acquisition. REAL_S1 cache calibration provenance was not re-derived here. Noise-LUT removal was not applied. This check uses the local cascade classifier, not the Colab 97.37% model.

Evidence: `groups_split_freeze.json`, `source_control_metrics.json`, `development_window_scores.csv`, `source_control.log`, `access_log.json`.
