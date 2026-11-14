# ML V3 Phase 0.16 — Cantarell domain adaptation

**Date:** 2026-11-11 (training + locked test completed)  
**Phase 0.15 reference:** [ML_V2_PHASE015_DOMAIN_SHIFT_REPORT.md](./ML_V2_PHASE015_DOMAIN_SHIFT_REPORT.md)  
**Zero-shot baseline (immutable):** [ML_V2_PHASE014_EXTERNAL_VALIDATION_REPORT.md](./ML_V2_PHASE014_EXTERNAL_VALIDATION_REPORT.md)

---

## Executive summary

| Item | Result |
|------|--------|
| Fine-tune from frozen SOS init | **COMPLETED** (early stop, patience 5) |
| Selected checkpoint | Epoch **15** (0-index **14**), val micro Dice **0.565** @ 0.50 |
| Best checkpoint SHA256 | `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f` |
| Locked test (22 scenes) @ 0.50 | Micro Dice **0.748**, IoU **0.597**, Prec **0.934**, Rec **0.623** |
| Zero-shot A (Phase 0.14) @ 0.50 | Dice **0.026**, IoU **0.013**, Prec **0.013**, Rec **0.999** |
| SOS frozen checkpoint | **Unmodified** (SHA verified) |

**Conclusion:** SOS pretraining plus conservative Cantarell fine-tuning **substantially improves** external Cantarell segmentation under the MARINeX tiled 1-channel protocol. This is **not** equivalent to the TinyUNet full-frame RGB benchmark, but test IoU (**0.597**) is in the same ballpark as the published **~0.605** contextual baseline.

**Caveat:** Recall **0.623** on test — missed oil remains; some scenes show **zero** recall on sparse slicks. Do not treat as production-ready without further validation.

---

## 1. Preservation

| Asset | Status |
|-------|--------|
| `experiments/ml_v2/.../checkpoint_best.pt` | SHA256 `b7e0c4c8…` **unchanged** |
| Phases 0.9–0.15 / 0.14 test metrics | **Frozen** |
| New weights | `experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt` only |

---

## 2. Dataset & input

Official **108 / 43 / 22**; mask **`>0` = slick** (`positive_if_gt0_v1`).  
`IMG-RGB` ch0, `divide_by_255`, 256×256 train tiles (overlap 64), scene mean-stitch for val/test — identical to Phase 0.14 inference.

---

## 3. Training configuration

| Parameter | Value |
|-----------|--------|
| Init | SOS epoch-3 weights |
| LR | 1e-5 AdamW |
| Batch 2, AMP off, augment hflip/vflip/rot90 |
| Epochs | 20 max; stopped after **20** with patience **5** (no val Dice gain since best) |
| Selection | **Max val micro Dice @ 0.50** |
| Duration | **3761 s** (~63 min) |
| Thermal | **319** pause events (~2030 s paused), max **87°C** (policy **90°C** emergency unchanged) |

**Fix during run:** augmented tiles now `.copy()` / contiguous (negative stride bug).

---

## 4. Training curves (validation @ 0.50)

| Epoch (1-based) | Train loss | Val micro Dice | Val precision | Val recall |
|-----------------|------------|----------------|---------------|------------|
| 1 | 0.801 | 0.208 | 0.117 | 0.967 |
| 8 | 0.401 | 0.360 | 0.230 | 0.831 |
| **15** | **0.367** | **0.565** | **0.435** | **0.806** |
| 20 | 0.341 | 0.239 | 0.137 | 0.938 |

Full history: `experiments/ml_v3/cantarell_sos_finetune_v0/epoch_history.json`, `history.csv`

---

## 5. Locked final test (n=22, threshold 0.50)

| Metric | **B — Fine-tuned** | **A — Zero-shot (0.14)** |
|--------|--------------------|---------------------------|
| **Dice** | **0.748** | 0.026 |
| **IoU** | **0.597** | 0.013 |
| **Precision** | **0.934** | 0.013 |
| **Recall** | **0.623** | 0.999 |
| FPR | 0.00048 | ~0.84 |
| PR-AUC | 0.856 | 0.766 (0.14 ref) |
| Mean pred FG % | **~2.0%** (per-scene mean) | **~84%** |

Manifest: `phase016_test_results.json`, `test_freeze.json`  
Galleries: `experiments/ml_v3/cantarell_sos_finetune_v0/test_gallery/` (22 panels)

**Test executed once** — re-run blocked by freeze file.

---

## 6. Comparison to TinyUNet (context only)

| | TinyUNet (published) | This experiment |
|--|----------------------|-----------------|
| Training | On Cantarell train | SOS init + Cantarell train |
| Input | 800×600 RGB full frame | 1-ch tiled 256, stitch |
| Test IoU ~0.605 | Informational | **0.597** micro IoU |

Direct numeric parity **not claimed**; protocol differs per Phase 0.15 audit.

---

## 7. Limitations

- Selected on **val** micro Dice; test used **once** @ 0.50 (no test tuning).
- Recall trade-off: fewer massive false-positive oceans, more **missed** slick pixels.
- Sparse-slick test tiles (e.g. IMG_07_TILE_001) can still score **0** Dice.
- Trained on **laptop GPU** with frequent **86°C** pauses — reproducibility may benefit from cloud reruns.
- Does **not** validate SOS internal val or REAL_S1_V1.

---

## 8. Recommendation

| Decision | Verdict |
|----------|---------|
| Cantarell transfer via SOS init + fine-tune | **YES — strong evidence** on this benchmark/protocol |
| Deploy as global production detector | **NO-GO** without recall review, protocol alignment, and independent QA |
| Retry training | Optional cloud rerun for cleaner thermal profile; current checkpoint is valid |

---

## 9. Artifact index

| Path | Description |
|------|-------------|
| `experiments/ml_v3/cantarell_sos_finetune_v0/checkpoints/checkpoint_best.pt` | Selected weights |
| `training_result.json` | Stop reason, thermal stats |
| `phase016_test_results.json` | Locked test + per-scene metrics |
| `scripts/ml_v3_phase16_cantarell_finetune.py` | Runner |
| `configs/training/cantarell_sos_vv_finetune_v0.yaml` | Config |

---

_Phase 0.16 complete: controlled adaptation executed; zero-shot vs fine-tuned test comparison documented._
