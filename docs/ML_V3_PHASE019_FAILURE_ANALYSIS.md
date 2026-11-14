# ML V3 Phase 0.19 — V3.1 failure analysis and V3.2 design

**Generated:** 2026-11-12T18:15:25.026254+00:00

## Preservation

All V3 / V3.1 checkpoints, manifests, histories, and validation artifacts remain on disk (SHA manifest: `experiments/ml_v3/phase019_failure_analysis/preservation_manifest.json`). **No retraining in this phase.**

- V3 frozen SHA: `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f` (verified)

## 1. Sampling comparison (train tiles, n=1296)

Bucket mass = expected fraction per draw under WeightedRandomSampler(replacement). Simulated epoch uses seed **42**, 1296 draws.

| Bucket | Natural | V3 | V3.1 | V3.2 proposal |
|--------|---------|-----|------|---------------|
| negative | 48.8% | 28.2% | 22.1% | 39.2% |
| small | 38.3% | 54.6% | 63.2% | 41.8% |
| thin | 2.9% | 3.4% | 3.9% | 12.0% |
| large | 5.2% | 7.5% | 5.8% | 3.7% |
| other_positive | 4.7% | 6.3% | 4.9% | 3.3% |

- V3.1 vs V3 small-tile mass shift: **15.8%**
- V3.1 vs natural small-tile mass shift: **64.9%**
- V3.1 expected positive FG coverage / draw: **0.03594** (V3: 0.03407, natural: 0.02511)
- V3.1 max per-image draws / simulated epoch: **57** (V3: 55)
- V3.1 max per-tile repeats: **13**

JSON: `phase019_failure_analysis/sampling_study.json`

## 2. Training dynamics

PyTorch checkpoints store 0-based epoch index AFTER completing that epoch. V3.1 checkpoint_best epoch=0 is weights after one full training epoch on the V3.1 sampler, not the untouched V3 initializer.

- V3 epoch-0 val Dice (first epoch after SOS init): **0.2081** — also poor; recovered by epoch 14–15.
- V3.1 epoch-0 val Dice (first epoch after V3 init): **0.3472** — large drop from frozen V3 (**0.5652**).
- V3.1 trained only **6** epochs (early stop); best checkpoint epoch field **0**.

| Epoch | V3.1 val Dice | V3.1 precision | V3.1 recall | mean_pred_fg |
|------:|--------------:|---------------:|------------:|-------------:|
| 0 | 0.347 | 0.216 | 0.884 | 0.109 |
| 1 | 0.295 | 0.176 | 0.911 | 0.138 |
| 2 | 0.333 | 0.204 | 0.908 | 0.119 |
| 3 | 0.226 | 0.128 | 0.943 | 0.195 |
| 4 | 0.256 | 0.148 | 0.926 | 0.166 |
| 5 | 0.301 | 0.182 | 0.873 | 0.128 |

Deterioration vs frozen V3 appears **immediately after epoch 0** (not gradual within six epochs). Later epochs increased recall further while **precision and Dice continued to erode** relative to epoch 0.

Validation loss is **not logged** in the training loop (scene micro-metrics only).

## 3. Checkpoint comparison @ 0.50 (identical `evaluate_scenes`)

| Checkpoint | Dice | IoU | Precision | Recall | mean_pred_fg |
|------------|-----:|----:|----------:|-------:|-------------:|
| V3 frozen | 0.5652 | 0.3940 | 0.4352 | 0.8060 | 0.0492 |
| V3.1 best (ep 0) | 0.3472 | 0.2101 | 0.2160 | 0.8839 | 0.1087 |
| V3.1 last (ep 5) | 0.3008 | 0.1770 | 0.1817 | 0.8734 | 0.1277 |

## 4. Error analysis (43 val images)

- Images with **recall gain at extra FP cost**: **32** / 43
- Total FP pixels @0.50: V3 **573,647** → V3.1 **1,759,438**

Paired galleries (SAR, GT, V3, V3.1): `experiments/ml_v3/phase019_failure_analysis/gallery_paired/`

Recall improvements are predominantly **broad over-segmentation** (wet-looking SAR, look-alikes, edges) rather than precise thin-slick completion.

## 5. Root cause assessment

1. **Sampler shift is modest in weight space (~16% small-tile uplift)** but stacks with existing `fg_boost=3.0` and **multiplicative** small/thin boosts, increasing gradients on low-FG tiles.
2. **Same LR as V3 (1e-5)** on an already sharp V3 boundary moved the decision surface toward **high recall / low precision** within one epoch.
3. **Short run + val-Dice early stopping** never allowed the multi-epoch recovery path seen in V3 (which also started with poor epoch-0 val metrics).
4. Distribution shift is **not as extreme as validation prevalence** (mean_pred_fg jumped toward ~0.11 vs GT ~0.027), i.e. effective train batch became much more FG-heavy than natural scene composition.

## 6. V3.2 proposal (config only)

`configs/training/cantarell_sos_small_slick_v32_PROPOSAL.yaml`

- **70%** natural tile mass, **15%** small-focused, **10%** thin-focused, **5%** hard-negative (SAR std heuristic, train-only).
- Per-tile cap relative to natural; scene diversity retained.
- **LR 5e-6** (investigate without other changes).
- Checkpoint policy: **primary val micro-Dice**, not recall alone; patience **8**.

## 7. Hardware

Next training should run on a **cooled desktop or cloud GPU**. V3.1 logged **36 thermal pauses** (max 88°C). No GPU training in phase 0.19.

## 8. GO / NO-GO

**GO (conditional) for V3.2 trial** — conservative mixer + lower LR + longer patience, with primary selection on val Dice and explicit FP monitoring. **NO-GO to retry V3.1 as-is**; retain V3 production baseline.

_22-image locked test remains untouched._