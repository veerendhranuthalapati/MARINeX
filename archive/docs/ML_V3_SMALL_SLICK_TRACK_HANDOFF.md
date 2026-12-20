# ML V3 — Small-slick recall track (handoff)

**As of:** 2026-11-13  
**Production Cantarell segmenter:** **V3 frozen** — `experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt`  
**SHA256:** `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f`  
**API:** `marinex-unet-v3-cantarell` @ threshold **0.50**

## Locked references

| Asset | Notes |
|-------|--------|
| V3 val @ 0.50 (43 img) | Dice **0.565**, prec **0.435**, rec **0.806** |
| V3 test @ 0.50 (22 img) | Dice **0.748**, prec **0.934**, rec **0.623** — **do not re-tune on test** |
| SOS zero-shot | `experiments/ml_v2/sos_vv_baseline_seed42/` (immutable init history) |

## Experiments (champion = V3 only)

| Phase | Dir | Sampler / LR | Val Dice @0.50 | Verdict | Report |
|-------|-----|--------------|----------------|---------|--------|
| 0.16 | `cantarell_sos_finetune_v0` | fg_boost 3.0, 1e-5 | **0.565** | **CHAMPION** | `ML_V3_PHASE016_*` |
| 0.17 | (diagnostics) | — | threshold sweep | no train | `ML_V3_PHASE017_*` |
| 0.18 V3.1 | `cantarell_sos_small_slick_v31` | component boosts + fg_boost | 0.347 | NO-GO (FP 1.76M) | `ML_V3_PHASE018_*` |
| 0.19 | `phase019_failure_analysis` | — | analysis | — | `ML_V3_PHASE019_*` |
| 0.20 V3.2 | `cantarell_sos_small_slick_v32` | 70/15/10/5 mix, **5e-6** | 0.542 | NO-GO (rec ↓) | `ML_V3_PHASE020_*` |
| 0.21 | `phase021_retrospective` | — (read-only) | paired re-eval | V3.3 proposed | `ML_V3_PHASE021_*` |
| 0.22 | `phase022_readiness` | — (audit) | — | V3.3 **ready, not trained** | `ML_V3_PHASE022_*` |

## Code entrypoints

```powershell
# Re-verify V3.2 vs V3 on val (CPU/GPU, no train)
& ".venv\Scripts\python.exe" scripts\ml_v3_phase20_small_slick_v32.py --eval-only

# V3.1 audit path
& ".venv\Scripts\python.exe" scripts\ml_v3_phase18_small_slick_v31.py --eval-only

# Failure analysis (no GPU train)
& ".venv\Scripts\python.exe" scripts\ml_v3_phase19_failure_analysis.py
```

## Lessons (train-only design)

1. **Stacking `fg_boost` with small-slick multipliers** → immediate val collapse / FP blow-up (V3.1).
2. **Stratified mixer without fg_boost** → stable FP, but **best checkpoint = epoch 0** and **no Dice gain** at 5e-6 (V3.2).
3. V3 itself had a **bad epoch-0 val** then recovered over **~15 epochs** at 1e-5; short early-stop on sub-V3 Dice may be too aggressive for mild sampler tweaks.

## Sensible next options (not executed)

| Idea | Risk | Gate |
|------|------|------|
| Longer V3.2 fine-tune, patience 12+, cloud GPU | time / cost | val Dice > 0.565, prec within −0.03 |
| Even smaller small/thin mix (e.g. 5% / 3%) | low recall gain | same |
| Val-only threshold / calibration | no architecture change | must not use 22-img test for selection |
| Loss change (Tversky) | **separate track** — explicitly rejected in 0.18/0.20 |

## Hardware

Laptop RTX 3060: use `configs/gpu_safety.yaml`; prefer **cloud or cooled desktop** for multi-epoch fine-tunes. V3.2 run: 44 pauses @ 88°C max.

## 22-image test

Run **once** only after freezing a candidate that beats V3 on **val Dice** and acceptable precision — **not yet authorized**.
