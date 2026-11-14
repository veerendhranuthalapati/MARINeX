# ML V3 Phase 0.23 — V3.3 training report

**Generated:** 2026-11-13T21:34:43.670890+00:00

## A. Executive summary

- Training started: **True**
- Training completed: **True**
- Hardware: {'cuda': True, 'policy_path': 'C:\\Users\\veere\\Desktop\\MARINeX\\configs\\gpu_safety.yaml', 'gpu_name': 'NVIDIA GeForce RTX 3060 Laptop GPU', 'vram_mib': 6143.5, 'is_rtx_3060_laptop': True, 'gpu_policy': {'pause_c': 86, 'resume_c': 80, 'emergency_stop_c': 90, 'max_pause_s': 900, 'launch_stable_s': 600, 'resume_stable_s': 0, 'poll_interval_ms': 1000, 'stale_reading_s': 15, 'supervisor_cooldown_c': 70, 'supervisor_min_cooldown_s': 600, 'supervisor_max_emergency_stops': 12, 'supervisor_latch_cooldown_s': 300}, 'temp_c_idle': 71.0, 'unattended_laptop_allowed': False, 'proceed_training': True}
- All six gates: **False**
- Decision: **REJECTED**

## B. Setup

- Init: V3 `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f`
- LR: 3e-06, patience: 12, min_epochs: 8
- Sampler: v33 92/5/2/1, no fg_boost
- Mask policy: frozen Cantarell `positive_if_gt0_v1`

## C. Epoch table

See `C:\Users\veere\Desktop\MARINeX\experiments\ml_v3\phase023_v33_training\epoch_table.csv`

## D. V3 vs V3.3 best

| Metric | V3 | V3.3 |
|--------|-----|------|
| Dice | 0.5652229506 | 0.6241533126939285 |
| Precision | 0.4352066806 | 0.5957232775279 |
| Recall | 0.8060174751 | 0.6554329037481128 |
| FP px | 573673 | 243943 |

## J. Acceptance gates

| Gate | Pass |
|------|------|
| dice | True |
| precision | True |
| recall | False |
| fp_pixels | True |
| small_slick_recall | False |
| thin_slick_recall | None |
| thin_slick_recall_status | cannot_establish_n_lt_5 |

## L. Recommendation

Retain V3 champion.

Test evaluation: **NO — gates failed**