# Claim verification | REAL_S1 cascade | 27 December 2026

VAL records only. TEST and Zenodo Part III were not opened. `MARINEX_SOLUTION_BRIEF.md` was not found in the repo, Desktop, or a repo-wide filename search.

| # | Claim | Status | Evidence | Notes |
|---|---|---|---|---|
| 1 | B0 VAL oil-scene P 0.785; global P 0.126 (max 0.127); look-alike pixel FPR 0.223; 90.5% of FP from look-alikes; 97.7% look-alike scenes flagged | confirmed | `experiments/real_s1/b0_real_s1_unet_seed42/metrics.json` L3500–L3529; `reports/real_s1/b0_full_validation_report.md` L16–L26 | Exact values: oil-scene P 0.7853, global P 0.1259, max P 0.1274, FPR 0.222774, share 0.905, flag 0.977. Report threshold 0.95 is max-Dice, not a fixed 0.50. |
| 2 | S1 VAL global P 0.370, R 0.574, AP_grid 0.363, look-alike FPR 0.057, 95.4% look-alike scenes flagged | confirmed | `experiments/real_s1/copilot_S1_scene_median_seed42/metrics.json` L2952–L3008 | Exact: P 0.37, R 0.5743, AP 0.3625, FPR 0.056691, flag 0.954. Report threshold 0.96. Config `val_scenes` is 120 (L40) but `best.selection` is `full_val` (L2952). |
| 3 | Hard-negative A2 did not change the target; global P stayed 0.126. Records say A2 never started | contradicted as a screen-A2 claim; confirmed for a different run | Screen: `reports/screen_2026-12-25/SCREEN_SUMMARY.md` L18, L30–L39 (A2 absent). Historical: `experiments/real_s1/20261105_a2_hardneg_seed42/metrics.json` L2, L2737 | Screen arm A2 has not started. The diagnosis referred to `20261105_a2_hardneg_seed42`, whose VAL global P is 0.126. That run exists. |
| 4 | pos_weight ≈ 70 on B0, A2, and S1 | confirmed for B0, S1, and historical A2; not checkable for screen A2 | B0 metrics L35: 70.06383090982227. S1 metrics L35: 69.91292349380322. Historical A2 metrics L31: 69.91292349380322. Screen A2 config `configs/screen/A2.yaml` L29: `auto_train_pixels` | Screen A2 has no trained pos_weight because it never ran. |
| 5 | Scene score is mean pixel probability over the 2048×2048 product | confirmed for the screen; contradicted for `real_s1_val.py` | `ml/screen/serial.py` L160–L161; `ml/screen/revised.py` L178–L179; `ml/screen/val_metrics.py` L25–L36; `ml/evaluation/real_s1_val.py` L164 | Screen reconstructs the 2048 map and averages all pixels as float64, unless A4 supplies a bag posterior. `val_metrics.py` stores the given score. Official VAL flags a scene if any predicted object pixel is > 0, not by mean probability. |
| 6 | Look-alike and no-oil masks are all zeros | confirmed | `docs/REAL_S1_LABEL_SEMANTICS.md` L9–L10; `ml/data/real/dataset.py` L385–L387; `reports/data_audit_2026-12-26/DATA_AUDIT.md` L80–L84 | Cache loader reads `mask.npy` as stored (L370) and does not rewrite masks. TRAIN/VAL audit measured 0% positive pixels on every look-alike and no-oil product. |
| 7 | Screen configs use [VH, VV]; older configs still say VV_VH | confirmed, with a naming split | Screen A1–A4 and A1b/A1c L7–L9; B1–B8 and C1–C3 inherit. Older: `configs/datasets/sentinel1_oilspill_real.yaml` L19 `[VV, VH]`; `configs/training/real_s1_v1_dualpol_unet_frozen_contract.yaml` L11 `[VV, VH]`; `configs/datasets/dataset_registry.yaml` L12 `VV,VH`; B0/S1 metrics L14 `VV_VH` | Every current `configs/screen/*.yaml` either lists VH then VV or inherits that. Frozen B0 yaml has `in_channels: 2` and no channel-name list (`configs/training/research/b0_real_s1_unet_frozen.yaml` L14). Cache order is TIFF order, not swapped (`ml/data/real/channel_meta.py` L3–L4). |
| 8a | Trujillo-Acatitla et al., Mar. Pollut. Bull. 2024; 99% classification; 90% combined IoU | confirmed | https://pubmed.ncbi.nlm.nih.gov/38850755/ | Abstract: CNN 99% classification accuracy; combined framework 95% accuracy and 90% IoU. |
| 8b | Krestenitis et al., Remote Sensing 2019; 65.06% mIoU | confirmed | https://www.mdpi.com/2072-4292/11/15/1762 | DeepLabv3+ highest mIoU 65.06%. |
| 8c | Solberg et al., RSE 2005 | confirmed as venue/year; no numeric claim locked | https://doi.org/10.1016/j.rse.2004.11.015 | Brekke and Solberg, Remote Sensing of Environment 95(1):1–13, 2005. Full text was not retrieved; no accuracy number is used. |
| 8d | Shaban et al., Sensors 2021 | confirmed | https://www.mdpi.com/1424-8220/21/7/2351 | Two-stage CNN then U-Net. Paper reports precision 84% and Dice 80% on its patches. |
| 8e | Zhu et al., CBD-Net, TGRS 2021 | confirmed | https://doi.org/10.1109/tgrs.2021.3115492 | IEEE TGRS, published 12 Oct 2021. SOS mIoU 83.42%, F1 87.87%. |
| 8f | JSTARS 2025 dual-pol DeepLab paper | confirmed | https://doi.org/10.1109/jstars.2025.3604418 | Tong and Xie, JSTARS 2025. Best reported mIoU 90.43% for P(A,H)+T(V,E)+C11. |
| 8g | JSTARS 2026 wind-field UNet++ paper | confirmed | https://doi.org/10.1109/jstars.2026.3708894 | UNet++ with SCSE and ERA5 U10/V10. SAR-UV: P 89.4%, R 83.4%, F1 85.7%, FPR 2.6%. |
| 9 | SOS patches are uint8, not Sigma0 dB | confirmed | `ml/data/sos/sentinel_vv.py` L2, L59, L69; `ml/data/multidataset/sos_dataset.py` L17, L30 | Loader documents uint8 PNG and divide-by-255, not Sigma0 dB. |

## Reuse and GulfOilSAR checks

`OilLookalikeClassifier` defaults to 3 input channels (`ml/models/classifier.py` L32). Registry construction can pass `in_channels=2` without changing that default (`ml/models/registry.py` L45–L46). M2 already has a 3-class attention scene head (`configs/training/research/m2_scene_mil.yaml` L33–L42; `ml/models/research/heads.py` L29–L39). Screen A4 uses that head with scene CE only (`configs/screen/A4.yaml`; `reports/screen_2026-12-25/PRE_REGISTRATION.md` L7). A4 can serve as stage 1 only if its bag posterior is the scene decision and its interpolated class-head map is not used as the oil mask.

GulfOilSAR: 65/65 manifest names contain start and stop UTC. `asf_listing.json` stores sceneName, url, bytes, md5, processingLevel only. Geolocation is not in the source names. A wind check needs location plus time; location would require reading SAFE annotation inside each zip, which this verification did not do. GulfOilSAR stays unused unless the user approves.

## Review corrections | 26 December 2026

The staged review corrected two earlier overclaims. Inputs are Sigma0 dB, so the dual-pol log-ratio is `VH_dB - VV_dB`, not a quotient of the two dB channels. Channel-stat AUROC 0.936282 shows that a statistical cue is available; it does not show that the segmenter ignored that cue (`DATA_AUDIT.md` L22, L28). User S1 threshold table and 80/80 scene-filter bounds were recomputed from saved VAL counts in `REVIEW_CHECK.md`.

## Could not verify

- `MARINEX_SOLUTION_BRIEF.md`: file not found.
- Solberg 2005 full-text numbers: Elsevier page did not load.
- Whether every REAL_S1 TIFF, not only the three DIMAP examples, is VH then VV.
- Whether historical B0/S1 loaders permuted channels because metrics store `VV_VH`.
- GulfOilSAR footprints: not in names or the local ASF listing.
- Screen A2 pos_weight after training: run does not exist.
