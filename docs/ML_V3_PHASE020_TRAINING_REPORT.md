# ML V3.2 Phase 0.20 — Controlled small-slick optimisation

**Generated:** 2026-11-13T09:13:02.504721+00:00

## Initial checkpoint

- V3 epoch-15: `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\cantarell_sos_finetune_v0\checkpoints\checkpoint_best.pt`
- SHA256: `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f` (verified=True)
- V3.2 best SHA: `3b7c5ba0cb421e30c64d954310fafc41033794d2c68e9544d401adf7b71176ba`

## Stratified sampler (no fg_boost stacking)

| Category | Target | Expected weight mass | Simulated epoch |
|----------|-------:|---------------------:|----------------:|
| natural | 70% | 70.0% | 70.2% |
| small | 15% | 15.0% | 16.0% |
| thin | 10% | 10.0% | 9.6% |
| hard_negative | 5% | 5.0% | 4.1% |

- Category counts (tiles): `{"natural": 603, "small": 497, "thin": 37, "hard_negative": 159}`
- Max per-image draw cap mass: **0.045**
- Epoch draw logs: `sampler_epoch_proportions.jsonl`

## Training

- LR: **5e-06** | patience: **8** | selection: val micro-Dice @0.50
- Status: completed
- Best epoch: 0
- Thermal: {'pauses': 44, 'paused_s': 308.2, 'max_temp_c': 88.0, 'policy_pause_c': 86, 'policy_resume_c': 80, 'policy_emergency_stop_c': 90, 'policy_max_pause_s': 900, 'policy_launch_stable_s': 600, 'policy_resume_stable_s': 0, 'policy_poll_interval_ms': 1000, 'policy_stale_reading_s': 15, 'policy_supervisor_cooldown_c': 70, 'policy_supervisor_min_cooldown_s': 600, 'policy_supervisor_max_emergency_stops': 12, 'policy_supervisor_latch_cooldown_s': 300}

## Validation vs V3 @ 0.50 (43 images)

| Metric | V3 | V3.2 |
|--------|-----|------|
| Micro Dice | 0.5652 | 0.5417 |
| Macro Dice | 0.5617 | 0.5606 |
| IoU | 0.3939 | 0.3715 |
| Precision | 0.4352 | 0.4276 |
| Recall | 0.8060 | 0.7391 |
| PR-AUC | 0.7479 | 0.6084 |
| FP pixels | 573,705 | 542,604 |
| FN pixels | 106,370 | 143,112 |
| Pred FG % | 0.0492 | 0.0459 |

## Training curves (9 epochs, early stop)

| Epoch | val Dice | precision | recall | mean_pred_fg | GPU max °C |
|------:|---------:|----------:|-------:|-------------:|-----------:|
| 0 **best** | 0.542 | 0.428 | 0.739 | 0.046 | 85 |
| 1 | 0.443 | 0.302 | 0.831 | 0.073 | 88 |
| 2 | 0.517 | 0.385 | 0.786 | 0.054 | 88 |
| 3 | 0.307 | 0.800 | 0.190 | 0.006 | 88 |
| 5 | 0.536 | 0.418 | 0.748 | 0.048 | 88 |
| 8 | 0.425 | 0.282 | 0.858 | 0.081 | 88 |

Later epochs oscillated (epoch 3 collapsed recall; epoch 8 chased recall at low Dice). **Val micro-Dice selection correctly kept epoch 0.**

Full CSV: `experiments/ml_v3/cantarell_sos_small_slick_v32/history.csv`

## Sampling-frequency analysis (per epoch)

Logged draw mix matches targets (~70/15/10/5) without V3.1-style fg_boost stacking:

- `sampler_epoch_proportions.jsonl` — e.g. epoch 0: natural **69.1%**, small **15.6%**, thin **9.0%**, hard_negative **6.3%**
- Max image draws/epoch: **23–25** (vs V3.1 ~57 at design stage)
- FG coverage per draw: **~0.019** (below V3.1 **0.036**, closer to natural **0.025**)

Aggregate draws: `sampler_draw_counts.json`

## False-positive / recall trade-off vs V3

| | V3 | V3.2 best (ep 0) |
|--|-----|------------------|
| FP pixels | 573,705 | **542,604** (slightly lower) |
| FN pixels | 106,370 | **143,112** (higher) |
| Recall | **0.806** | 0.739 |
| Precision | 0.435 | **0.428** (similar) |
| Pred FG % | 0.049 | 0.046 |

V3.2 **did not repeat V3.1 over-segmentation** (no 1.76M FP pixels). It **under-recovered** oil vs V3 while **missing micro-Dice** (−0.024).

## Checkpoints

| File | SHA256 |
|------|--------|
| `checkpoints/checkpoint_best.pt` | `3b7c5ba0cb421e30c64d954310fafc41033794d2c68e9544d401adf7b71176ba` |
| `checkpoints/checkpoint_last.pt` | `f917532d44f133642f4b48c82ac46209832b4c9f742434d2e4faf94e968b3af9` |

Paired galleries: `phase020_training/gallery_paired/`

## Hardware

RTX 3060 laptop: **18.8 min** train time, **44** thermal pauses (**308 s** paused), max **88 °C** (policy 86/80/90). Completed without emergency stop.

## Decision

**NO-GO — retain V3 champion** (`cantarell_sos_finetune_v0`). V3.2 stratified sampler + lower LR avoided V3.1 FP blow-up but did not beat V3 on val Dice or recall at 0.50.

_22-image locked test not used._