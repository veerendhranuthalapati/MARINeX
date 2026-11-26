# ML V3 Phase 0.24 — V3 vs V3.3 retrospective

**Generated:** 2026-11-14T07:27:49.814645+00:00

## 1. Executive summary

- **V3.3 recover V3 recall by threshold only?** YES — V3.3 can match V3 recall under V3 precision/FP constraints by lowering threshold (validation only)
- **Precision when recall matched (t=0.35):** 0.4474144753933618
- **Any threshold passes all six promotion gates?** False
- **Passes five estimable gates (thin N/A)?** True
- **Dominant bottleneck:** B (B)
- **Small-slick finding:** Small-slick mean recall slightly below V3 at 0.50; lower threshold raises tag recall on some scenes but not uniformly.
- **Thin-slick:** Thin-slick recall is not estimable on the current validation set.
- **Next step:** Option A — operating-point investigation (independent validation required before any deploy)
- **V3.3 status:** POTENTIAL ALTERNATIVE OPERATING POINT — REQUIRES INDEPENDENT VALIDATION

## 2. Context

Read-only analysis on Cantarell validation (43 images). Threshold convention: `pred = (sigmoid_prob >= t)`.
Mask policy in code: `positive_if_gt0_v1` (Cantarell LABELS-1D: FG mask>0).

## 3. Checkpoint verification

{
  "v3_path": "C:\\Users\\veere\\Desktop\\MARINeX\\experiments\\ml_v3\\cantarell_sos_finetune_v0\\checkpoints\\checkpoint_best.pt",
  "v3_sha256": "6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f",
  "v3_expected_sha": "6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f",
  "v3_sha_match": true,
  "v33_path": "C:\\Users\\veere\\Desktop\\MARINeX\\experiments\\ml_v3\\cantarell_sos_small_slick_v33\\checkpoints\\checkpoint_best.pt",
  "v33_sha256": "41609a49a7f974799bb0f07e46920031830242701e51d968bca76978b24e3e68",
  "v33_reported_sha": "41609a49a7f974799bb0f07e46920031830242701e51d968bca76978b24e3e68",
  "mask_policy_code": "positive_if_gt0_v1",
  "mask_policy_user_doc_v080_note": "Repository Cantarell eval uses mask>0, not >=200 ambiguous band.",
  "n_val_images": 43,
  "comparison_fair": true
}

## 4. Baseline reproduction @0.50

| Model | Reported | Recomputed | Δ dice |
|---|---:|---:|---:|
| V3 | 0.5652229506 | 0.5652341807 | 1.12e-05 |
| V3.3 | 0.624153 | 0.6243597875 | 2.06e-04 |

Reproduction OK: **True**

## 5–7. Threshold sweep & operating points

Highest V3.3 threshold with recall ≥ V3 under V3 prec/FP ceiling: **0.35** (Dice 0.5765, Prec 0.4474, Rec 0.8102, FP 548776)

**Scientific note:** Thresholds tuned on this 43-image validation set are exploratory; they do **not** authorize production promotion.

## 8–12. Distributions, calibration, FN, small/thin, sampler

Prob separation (mean oil−bg): V3=0.6577, V3.3=0.5471

Brier: V3=0.02067, V3.3=0.01727

## 13–15. Strategy table, bootstrap, diagnosis

[
  {
    "model": "V3",
    "main_change": "Baseline fg-boost fine-tune",
    "dice": 0.5652229506226353,
    "precision": 0.4352066805681082,
    "recall": 0.8060174751475103,
    "fp_pixels": 573673,
    "small_slick_recall": 0.5391117669560754
  },
  {
    "model": "V3.1",
    "main_change": "Aggressive small-slick sampling",
    "dice": 0.3471912128112365,
    "precision": 0.2160192498356857,
    "recall": 0.8839408791545412,
    "fp_pixels": 1759390,
    "small_slick_recall": null
  },
  {
    "model": "V3.2",
    "main_change": "Stratified 70/15/10/5 mixer",
    "dice": 0.5417631380303142,
    "precision": 0.42750017394897916,
    "recall": 0.7393880051637748,
    "fp_pixels": 543047,
    "small_slick_recall": null
  },
  {
    "model": "V3.3",
    "main_change": "Mild 92/5/2/1 stratified, lr 3e-6",
    "dice": 0.6241533126939285,
    "precision": 0.5957232775279,
    "recall": 0.6554329037481128,
    "fp_pixels": 243943,
    "small_slick_recall": 0.5191944001572657
  }
]

{
  "n_bootstrap": 2000,
  "seed": 42,
  "threshold": 0.5,
  "micro_dice_diff_v33_minus_v3": {
    "mean": 0.05761096197491307,
    "p2.5": -0.02917221511969821,
    "p97.5": 0.1362950013099034
  },
  "micro_recall_diff": {
    "mean": -0.14296908704563388,
    "p2.5": -0.22879263989490514,
    "p97.5": -0.05124318052688238
  },
  "micro_precision_diff": {
    "mean": 0.15359915879606698,
    "p2.5": 0.10108224896136359,
    "p97.5": 0.19655101960215893
  },
  "note": "Image-resampled micro metrics; not identical to macro mean of per-image scores."
}

## 16–17. Recommendation & limitations

V3.3 improves precision/Dice at 0.50 but trades recall. Promotion gates fail at the training-selected checkpoint; any threshold fix is validation-exploratory only.

- Locked test: **not used**.
- Weights: **not modified**.
- 43-scene validation limits statistical power; threshold sweeps are exploratory.

## 19. Artifact inventory

- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\checkpoint_verification.json`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\baseline_metrics_reproduced.json`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\threshold_sweep.csv`
- `C:\Users\veere\Desktop\MARINeX\docs\ML_V3_PHASE024_RETROSPECTIVE_OPERATING_POINT_REPORT.md`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\dice_vs_threshold.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\precision_vs_threshold.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\recall_vs_threshold.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\iou_vs_threshold.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\fp_pixels_vs_threshold.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\fn_pixels_vs_threshold.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\plots\precision_recall_curve.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_12_TILE_013.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_13_TILE_005.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_19_TILE_018.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_12_TILE_010.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_12_TILE_004.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_13_TILE_003.png`
- `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase024_retrospective\overlays\IMG_12_TILE_012.png`