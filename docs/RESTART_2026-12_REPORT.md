# Restart 2026-12 Phase A report

This is the Phase A stop report. Full tables are in `reports/restart_plan_2026-12/`.

Phase B and Phase C were not run. No GPU training or inference was started. The image 7z archives are not on disk, so product-ID recovery stopped. Open TEST and Part III were not scored.

Channel order on three local oil TIFFs is band 0 VH, band 1 VV. The loader order was not changed. A proposed label patch is in `reports/restart_plan_2026-12/proposed_channel_label_fixes.patch` and was not applied.

Valid-pixel audit of 2567 open scenes: collar fraction (both channels exactly 0 on more than 5% of pixels) is 7.3% of oil scenes, 15.3% of look-alike scenes, and 15.6% of no-oil scenes. The share of look-alike false-positive pixels near invalid regions was not computed, because saved B0 tables have no pixel maps.

B0 epoch 18 at threshold 0.95: global precision 0.126, recall 0.581. If every look-alike prediction is removed, precision is 0.603. The top 10 look-alike scenes hold 45% of look-alike false-positive pixels. A scene-area cap of 0.10, chosen from TRAIN mask statistics only, gives VAL precision 0.640 and oil-scene recall 0.404, and drops 9 oil scenes.

`git status --short` still shows the pre-existing dirty tree. This task added `ml/data/real/channel_meta.py` and `ml/tests/test_channel_meta.py`. Frozen checkpoints, manifests, splits, caches, and existing experiment folders were not modified.
