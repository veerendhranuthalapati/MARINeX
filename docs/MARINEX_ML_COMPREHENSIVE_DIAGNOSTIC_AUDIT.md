# MARINeX — Comprehensive machine learning diagnostic audit

**Mode:** Read-only forensic audit (no training, no weight/manifest/split changes).  
**Date:** 2026-11-26  
**Auditor stance:** Independent; evidence-tagged conclusions only.  
**Companion artifacts:** `docs/MARINEX_ML_FINDINGS.csv`, `docs/MARINEX_EXPERIMENT_COMPARISON.csv`, `docs/MARINEX_ML_ROADMAP.md`.

---

## Section 1 — Executive summary

**How good is the ML pipeline?**  
It is **strong on the synthetic, engineered SAR domain** and **weak on the real Zenodo REAL_S1_V1 dual-pol segmentation task** that matters for look-alike-rich operational seas. A parallel **Cantarell/SOS V3** track achieves high precision on a **small, different benchmark** but **does not resolve REAL_S1 look-alike confusion**.

**What is working?**

- End-to-end **REAL_S1** infrastructure: 3020-sample NPZ cache, group-aware splits, trainer with full-VAL evaluation hooks, Round-1 loss/sampler forensics, GPU safety, and read-only checkpoint evaluation.
- **Synthetic** production model: frozen U-Net with documented test IoU **0.8857** (`reports/final_model_benchmark.md`).
- **Cantarell V3** champion: frozen test @0.50 — Dice **0.748**, precision **0.934**, recall **0.623** on 22 scenes (`experiments/ml_v3/cantarell_sos_finetune_v0/test_freeze.json`).

**What is not working?**

- **Global pixel precision** on REAL_S1 full validation: **does not reach 0.70** at any threshold; best ≈ **0.143** @ thr 0.9 (baseline epoch 14, 386 scenes) per `docs/REAL_S1_A2_PRELAUNCH.md` and `reports/real_s1_round1/summary.json`.
- **Look-alike discrimination:** ~**23%** look-alike pixel FPR @0.5; **~89%** of false-positive pixels from look-alikes (same sources).
- **Object-level detection:** object F1 ≈ **0.174** @0.65 (min area 100 px) on full VAL — pixel recall overstated by large slicks.
- **A2 hard-negative sampling** (18 epochs, interrupted): **no improvement** in `val_ap_grid` vs baseline full-VAL reference; precision continues to **collapse while recall rises** (epoch 18: P **0.0497**, R **0.8251** on 386 scenes — `experiments/real_s1/20261105_a2_hardneg_seed42/history.csv`).

**Main bottleneck:** The model learns **generic dark SAR structure** sufficient for oil-scene recall, but **cannot separate oil from look-alike** at pixel level under the REAL_S1 label semantics (look-alikes are **all-zero masks**; class comes only from archive provenance — `docs/REAL_S1_LABEL_SEMANTICS.md`).

**Fix first:** (1) **Evaluation hygiene** — never select models on 48-scene VAL; (2) **Look-alike false-positive objective** (pos_weight alignment + region classifier or empty-crop FP term — one at a time); (3) **Dataset content dedup** — one confirmed **train/test byte-identical pair** (see Phase 1.2).

---

## Section 2 — Overall ML health assessment

| Subsystem | Health | Basis |
|-----------|--------|--------|
| **Dataset (REAL_S1)** | **Amber** | Full cache verified (3020); splits match reference counts; **1 cross-split hash duplicate**; channel order **UNKNOWN** |
| **Preprocessing** | **Amber** | Consistent `clip(-50,10)`; **264 scenes** with `val_max==0`; zero/nodata semantics need quantification |
| **Architecture** | **Green** | U-Net 2×256 matches contract; not evidence-limited vs look-alike task |
| **Sampling** | **Amber** | Positive-window + hard-negative implemented; A2 did not fix FP; 71.3% empty crops |
| **Loss** | **Amber** | BCE dominates learning; Dice constant on empty crops misleads loss monitoring; pos_weight **2.68×** mismatch to crop prevalence |
| **Optimisation** | **Green** | AdamW stable; not primary blocker |
| **Validation** | **Red → Amber** | Full 386 VAL pipeline exists post-baseline; **historical runs selected on 48 scenes** |
| **Look-alike discrimination** | **Red** | Dominant failure; calibration ECE 0.254 on look-alikes (Round-1) |
| **Generalisation** | **Unknown** | Group = image product not acquisition; LOCKED_TEST unused in tuning (good) but not reported here |
| **Post-processing** | **Unknown** | Minimal in REAL_S1 trainer path; not measured as separate stage |
| **Compute** | **Amber** | Thermally limited; workers=0; eval dominates wall-clock |

No arbitrary single score is assigned; the **lowest health** is **look-alike discrimination + REAL_S1 validation/selection protocol history**.

---

## Section 3 — Top 10 bottlenecks (ranked)

| Rank | Issue | Severity | Confidence | Impact | Recommendation |
|------|-------|----------|------------|--------|----------------|
| 1 | Look-alike pixel false positives | **Critical** | CONFIRMED | Destroys global precision; 89% FP from look-alikes | Region classifier E8; empty-crop FP ablation A3; do not chase training Dice |
| 2 | Metric/selection protocol split (48 vs 386 VAL) | **High** | CONFIRMED | Wrong checkpoint narrative; optimistic subset | R1 full VAL re-score; freeze selection key in all runs |
| 3 | pos_weight vs sampled crop prevalence | **High** | CONFIRMED | Pushes recall, harms calibration | E5: pos_weight ~26 + VAL threshold sweep |
| 4 | Semantic difficulty: zero-mask look-alikes | **High** | CONFIRMED | Segmentation-only must infer class from texture/context | Multi-task or second-stage region classifier |
| 5 | Object-level under-performance | **High** | CONFIRMED | Low object F1 ~0.17 | Object metrics in gates; small-slick tagging |
| 6 | Train/test content duplicate (1 pair) | **Medium** | CONFIRMED | Biases TEST; explains audit disagreements | Dataset v2 dedup (F007) |
| 7 | Channel order VV/VH | **Medium** | UNKNOWN | Wrong science + wrong detector channel assumption | Metadata dossier + E7 swap ablation |
| 8 | NoData / exact 0 dB pixels | **Medium** | STRONGLY SUSPECTED | 264 scenes; detector excludes 0 blocks | Forensic map (R4) |
| 9 | Training loss misinterpretation (empty Dice) | **Medium** | CONFIRMED | Teams track unreachable loss floor | E4 positive_only logging |
| 10 | Thermal / epoch time budget | **Medium** | CONFIRMED | Limits experiment throughput | Sequential single-variable studies; inference-only sweeps first |

---

## Section 4 — What is already working (do not churn)

1. **Group-aware split + LOCKED_TEST policy** — `ml/data/real/scene.py`; counts verified: TRAIN **1798**, VAL **386**, TEST **386**, LOCKED **450** (`data/splits/real_s1_v1_split.json`).
2. **Metrics single-source pattern** — `ml/evaluation/metrics.py` used in Round-1 analyses.
3. **REAL_S1 trainer immutability practices** — manifest/split hash checks, integrity freeze (`scripts/real_s1_freeze_experiment.py`).
4. **A1 positive_only Dice** — gradient-equivalent bookkeeping (`docs/REAL_S1_A2_PRELAUNCH.md` §2; tests in `ml/tests/test_real_s1_round1.py`).
5. **Synthetic baseline frozen artifacts** — per `AGENTS.md` DO NOT TOUCH list.
6. **Cantarell V3 test freeze** — reproducible champion SHA and test metrics.
7. **NPZ cache corpus** — **3020 verified** entries (`cache_index.csv`).

---

## Section 5 — What is failing (concrete evidence)

### 5.1 REAL_S1 global segmentation quality

At **threshold 0.5**, **all 386 VAL scenes**, baseline best checkpoint (epoch 14), post-hoc full VAL (`docs/REAL_S1_A2_PRELAUNCH.md`):

- Global P / R / Dice: **0.127 / 0.624 / 0.212**
- Oil-scene P / R: **0.728 / 0.624** (looks acceptable **within oil scenes only**)
- Look-alike pixel FPR: **0.232**
- Global precision ≥ 0.70: **NOT REACHABLE** (max global P **0.143**)

### 5.2 A2 hard-negative experiment

`experiments/real_s1/20261105_a2_hardneg_seed42/history.csv`:

| Epoch | val_dice | val_precision | val_recall | val_ap_grid | crops_hard_negative |
|------:|---------:|--------------:|-----------:|------------:|--------------------:|
| 12 | 0.1657 | 0.0928 | 0.7728 | **0.1055** | 929 |
| 18 | 0.0937 | 0.0497 | 0.8251 | 0.066 (approx) | — |

Compared to baseline full-VAL AP_grid **0.1149** (epoch 14). **Hard-negative crop placement alone is insufficient.**

### 5.3 Visual failure evidence

- `reports/real_s1_visual_audit/worst_false_alarms.png` — VAL worst-case FP overlays (look-alike / no-oil dominated).
- `reports/real_s1_visual_audit/audit.json` — documents multi-million FP pixels @0.70 on look-alike scenes (e.g. `R8253899_lookalike_00406.tif`).

### 5.4 Cantarell V3.3 vs V3 (different domain)

`docs/ML_V3_PHASE025_INDEPENDENT_OPERATING_POINT_EVALUATION.md`: V3.3 @0.35 **higher recall** but **material precision cost** vs V3 @0.50 on **22 test scenes**; **V3 remains champion**. Val→test recall drop for V3.3 (0.810 → 0.640) shows **operating-point fragility**.

---

## Section 6 — Root cause analysis

### Root causes

1. **Task–label formulation gap:** Look-alikes are negatives with **identical mask geometry to no-oil**; the only signal is **SAR appearance**, which overlaps oil darkness (`docs/REAL_S1_LABEL_SEMANTICS.md`).
2. **Optimisation target mismatch:** Weighted BCE + sampling raises **oil pixel recall** but **global precision** is ruined by look-alike sea pixels classified as oil (Round-1 §4–5).
3. **Historical checkpoint selection on 48-scene VAL** — higher GT prevalence and unlucky zero-FP no-oil scenes (`docs/REAL_S1_ROUND1_ANALYSIS.md` §5).

### Contributing factors

- pos_weight **69.91** vs crop neg/pos **~26** (`reports/real_s1_round1/summary.json`).
- Empty-mask Dice **constant 0.7133** (~half of logged loss) — monitoring noise, not learning blocker.
- Batch size **2** prevents batch-Dice from penalising empty-batch FPs.
- Thermal pauses / long full VAL → few complete comparative runs.

### Symptoms (not root causes)

- High training Dice with collapsing VAL precision (A2 epoch 18).
- High oil-scene precision with catastrophic global precision.
- High pixel recall with object F1 **~0.17**.

### Unknowns

- Definitive **VV/VH channel order** in TIFF stack.
- Full **zero-dB** spatial structure across 3020 scenes.
- LOCKED_TEST performance of latest REAL_S1 checkpoints (not evaluated in this audit).

---

## Phase 0 — Repository and experiment discovery

### Inventory (principal runs)

See **`docs/MARINEX_EXPERIMENT_COMPARISON.csv`** for the full table. Summary:

| Experiment | Status | Notes |
|------------|--------|-------|
| `full_20261105_slow_seed42` | **20 epochs**, best ckpt present | VAL **48** during training; full 386 analysed post-hoc |
| `20261105_a2_hardneg_seed42` | **18 epochs**, no `DONE` | Full VAL each epoch; hard-negative **~915–929** crops/ep |
| `a4_cropweight_*`, `a5_brightness_*` | **Partial** (9 / 6 epochs) | Ablation series incomplete |
| Cantarell `cantarell_sos_finetune_v0` | **Frozen champion** | Test freeze executed |
| `cantarell_sos_small_slick_v33` | Trained; **gates rejected** | Phase 0.23 report |
| Synthetic `marinex_unet_v1.pt` | **Production frozen** | Separate domain |

### Provenance highlights (baseline REAL_S1)

From `experiments/real_s1/full_20261105_slow_seed42/config.yaml`:

- seed **42**, tile **256**, crops/image **4**, positive_fraction **0.5**
- pos_weight **69.9129**, AdamW **lr 1e-3**, batch **2**, AMP **off**
- normalisation **`clip(-50,10)`**, channels **`VV_VH`** (ordering not physically verified)

Round-1 measured sampler: **7192 crops/epoch**; draw counts oil positive_window **1706**, uniform **5486**; class crops oil **3404**, no_oil **1876**, lookalike **1912** (`reports/real_s1_round1/summary.json`).

---

## Phase 1 — Dataset forensics

### 1.1 Composition — **CONFIRMED**

`data/splits/real_s1_v1_split.json` matches historical reference counts and class breakdown (TRAIN oil **851**, lookalike **478**, no_oil **469**).

Manifest CSV lists **3020** rows (classes include LOCKED_TEST parts). **Training uses cache:** **3020 verified** NPZ (`C:\Users\veere\marinex_data\processed\sentinel1\cache`).

### 1.2 Leakage — mixed checks

| Check | Result | Confidence |
|-------|--------|------------|
| `parent_scene_id` disjoint across train/val/test | **PASS** | CONFIRMED (`scene.assert_no_leakage`) |
| `image_sha256` cross-split among 3020 verified | **1 train/test collision** | CONFIRMED (this audit, cache index) |
| `image_sha256` duplicate within TRAIN | **1 group (2 samples)** | CONFIRMED |

**Discrepancy explanation:** Earlier **group-level** audits pass while **content-hash** audits can fail if the same bytes appear under different `sample_id` groups. `scripts/audit_real_s1.py` on **downloaded pilot only** would show **0** duplicates; full cache shows collisions.

**Affected pair (cross-split):**

- `R8346860_oil_00007.tif` (**TRAIN**) and `R8346860_oil_01339.tif` (**TEST**) — same `image_sha256` prefix `927b382e…`

**Performance impact:** Small cardinality but **invalidates strict TEST claims** until removed or excluded. **Do not modify splits in this audit** — document for dataset v2.

### 1.3 Integrity — **STRONGLY SUSPECTED / partial**

Cache index: `has_nan=False`, `has_inf=False` for sampled rows; dimensions **2048×2048×2 float32**. Pairing via verified cache build pipeline.

**Crop/mask alignment:** REAL_S1 dataset uses shared crop coordinates for image and mask in `ml/data/real/dataset.py` (standard pattern); not re-measured tile-by-tile in this audit.

### 1.4 Pixel imbalance — **CONFIRMED**

TRAIN only, from cache index:

- Positive pixels: **106,346,745** / **7,541,358,592** → **1.4102%** (matches historical **1.41%**).

### 1.5 Look-alike quality — **CONFIRMED structural limitation**

All look-alike masks are **zeros by design**; discrimination is **purely visual**. Ambiguity between natural films and oil is **in the dataset semantics**, not a labelling bug.

### 1.6 Visual inspection — **available**

- Contact sheet: `reports/real_s1_visual_audit/worst_false_alarms.png`
- Metadata sample: `reports/real_s1_visual_audit/original_tiff_metadata.json` (no band names proving VV/VH order)

---

## Phase 2 — SAR preprocessing

### 2.1 Channels — **UNKNOWN**

Config assumes ch0/ch1 = VV/VH. Empirical contrast and hard-negative detector use **channel 1** (`ml/data/real/hard_negatives.py` lines 32–36). TIFF tags show georef on sample but **not polarisation labels**.

### 2.2 Normalisation — **NOT A PROBLEM (contract)**

`clip(-50,10)` per tile — deterministic, no split leakage (`ml/data/real/dataset.py` module docstring). Whether it removes tail signal: **POSSIBLE** — not remeasured on full cache in this audit.

### 2.3 Zeros — **STRONGLY SUSPECTED**

**264** verified rows with `val_max == 0` in cache index. Detector treats **exact 0** as nodata inside blocks. Requires spatial audit (roadmap R4).

### 2.4 Channel usefulness — **POSSIBLE**

Round-1 and hard-negative docs: **ch1** separates oil vs sea more than ch0. **VV−VH derived channel** not in current REAL_S1 trainer (would be **separate experiment**).

---

## Phase 3 — Sampling and imbalance

### 3.1 — **CONFIRMED**

Implementation matches Round-1 counts (`summary.json`). A2 adds **hard_negative** draw count logged in `history.csv`.

### 3.2 Positive-window — **STRONGLY SUSPECTED**

Positive-window prevalence **12.39%** vs uniform **0.98%** (Round-1). Over-represents **large/easy oil** regions relative to uniform context.

### 3.3 Hard negatives — **CONFIRMED limited value**

Detector covers **59%** oil pixels on TRAIN but flags **1.3%** oil-free windows inside oil images (`docs/REAL_S1_A2_PRELAUNCH.md` §7). Training through 18 epochs **did not beat** baseline AP_grid.

### 3.4 Ablation recommendations

See **Phase 17** matrix in `docs/MARINEX_ML_ROADMAP.md`.

---

## Phase 4 — Architecture

U-Net **5 down / 4 up**, base **32**, 2 input channels — matches `config.yaml`. Parameter count **~7.76M** cited in project docs (not re-counted here: local venv lacked `typing_extensions` for torch import).

**Capacity verdict:** Train/val divergence is **task/discrimination-limited**, not obviously under-capacity (train Dice rises while VAL precision falls).

**Alternatives (proposals only):** ResNet encoder, attention U-Net — justify only if E8/E5 stall; VRAM and thermals argue against large transformers on this host.

---

## Phase 5 — Loss

- **BCEWithLogitsLoss** with `pos_weight` — dominates gradients on empty crops (median grad ~2.7e-4 vs Dice ~4.5e-13 empty).
- **Dice per_sample** — empty crop contribution **71.33%** of crops, **~49%** of loss magnitude, **~0** gradient.
- **Alternatives:** Tversky/Focal proposals exist in `configs/training/phase017_exp_*_PROPOSAL.yaml` — **NOT TRAINED** on REAL_S1 in completed runs reviewed.

---

## Phase 6 — Optimiser / LR

AdamW **1e-3**, cosine **T_max=epochs**, wd **1e-4**. A2 intended **stop-after-epoch 12** but ran to **18** without `DONE`. No evidence AdamW is wrong relative to look-alike failure.

---

## Phase 7 — Training dynamics

**Baseline (48-scene):** best val_dice **0.275** epoch **14** (`history.csv`).  
**Baseline full VAL:** see Section 5.1.  
**A2:** precision/recall divergence worsens after epoch ~12.

---

## Phase 8 — Validation methodology

**CONFIRMED critical issue:** baseline `config.yaml` lists **val_scenes: 48** and explicit `val_sample_ids`. Newer protocol uses **386** and selection key `[reachable, R@P≥0.7, AP_grid]` (`docs/REAL_S1_A2_PRELAUNCH.md`).

**Rules:**

- Do not compare **48-scene** trainer metrics to **386-scene** reports.
- Distinguish **global pixel (micro)** vs **per-scene macro** vs **oil-scene-only** metrics.
- Object metrics: connected components with minimum area — baseline object F1 **0.174**.

**Threshold policy:** Historical global P≥0.7 target **unmet** — report honestly as **NOT REACHABLE**.

---

## Phase 9 — Failure case analysis

**Categories observed (VAL, evidence in visual audit + Round-1):**

| Type | Pattern |
|------|---------|
| FP | Biogenic/dark look-alikes, low-wind slick-like textures |
| FP | High-confidence bins on look-alike pixels (ECE 0.254) |
| FN | Small / thin slicks (object recall low) |
| Quality | Over-segmentation of dark sea regions |

Quantised failure map asset: **`reports/real_s1_visual_audit/worst_false_alarms.png`**.

---

## Phase 10 — Look-alike discrimination

Segmentation **alone** is **insufficient** given mask semantics. Synthetic track showed two-stage **SegFormer + classifier** improved FPR on **synthetic** data (`reports/final_model_benchmark.md`) but was **not selected** for production IoU.

**Recommendation:** Region-level classifier after segmentation proposals (E8); **forbid** whole-scene rejection when mixed content possible.

---

## Phase 11 — Generalisation

Splits are **not geographic-acquisition aware** — only image-product grouped. **UNKNOWN** transfer to unseen seas until LOCKED_TEST one-shot evaluation.

Cantarell **val→test** gap for V3.3 illustrates **operating-point generalisation risk** even on small n=22.

---

## Phase 12 — Post-processing and calibration

REAL_S1 trainer: threshold at inference; limited morphological pipeline in training eval. **Calibration:** pooled ECE **0.078**, look-alike **0.254** (Round-1). Temperature scaling **proposed**, not applied in champion REAL_S1 ckpt.

---

## Phase 13 — Ensemble

V3 + V3.3 errors are **correlated** (same architecture family, finetune variants). **Ensemble deprioritised** until a **diverse** model exists (e.g. REAL_S1 dual-pol vs Cantarell 1-ch) — **STRONGLY SUSPECTED** low complementarity for look-alike FP.

---

## Phase 14 — Explainability

`ml/explainability/methods.py` exists; **not wired** to REAL_S1 tiled 2-ch inference in product path (per prior session notes). Heatmaps risk highlighting **large dark regions** — same failure mode.

---

## Phase 15 — Computational performance

Round-1 probe (`reports/real_s1_round1/probe_batch_thermal.json`):

- Batch 2: ~52.5 ms/sample GPU; T_max **90°C** unpaced
- Throughput saturates ~batch 4
- Load **0.139 s/crop** median, workers **0**

CUDA stability history: native AV issues documented (`docs/REAL_S1_CUDA_STABILITY_REPORT.md`); full cache eventually trained with safety infra — treat thermals as **hard constraint**.

---

## Phase 16 — Ranked improvements

See **`docs/MARINEX_ML_ROADMAP.md`** for prioritised experiments with costs and gates.

---

## Phase 17 — Controlled experiment matrix

| ID | Experiment | Research question |
|----|------------|-------------------|
| E0 | Existing REAL_S1 best ckpt | Current full-VAL performance? |
| E1 | A2 completed vs baseline | Does hard-negative sampling help? (**current data: no**) |
| E2 | Independent seed | Variance? |
| E3 | AdamW LR | Optimisation limit? |
| E4 | Positive-only Dice | Logging only / same gradients |
| E5 | pos_weight ~26 | Class weight appropriate? |
| E6 | Sampling ratios | Crop distribution optimal? |
| E7 | Channel swap ablation | Channel order matters? |
| E8 | Look-alike classifier | FP reduction? |
| E9 | Alternative architecture | Representation limit? |
| E10 | Ensemble | Complementary errors? (**defer**) |

Each experiment: one independent variable; LOCKED_TEST excluded from selection.

---

## Section 7 — Experiment comparison

Use **`docs/MARINEX_EXPERIMENT_COMPARISON.csv`**. **Never compare** REAL_S1 global metrics to Cantarell test metrics directly.

---

## Section 8 — Recommended improvements

| Horizon | Actions |
|---------|---------|
| **Immediate** | R0–R4 in roadmap; full VAL checkpoint sweep |
| **Short-term** | E5 pos_weight; E8 classifier pilot |
| **Medium-term** | Dataset v2 dedup; post-processing objects |
| **Long-term** | Acquisition-aware splits if metadata allows; LOCKED_TEST one-shot |

---

## Section 9 — Experiment roadmap

Detailed week-by-week plan: **`docs/MARINEX_ML_ROADMAP.md`**.

---

## Section 10 — Reproducibility and risks

- **A2 incomplete** (18/30 epochs, no DONE).
- **Manifest `downloaded=True` only 36** while cache has 3020 — provenance confusion for external readers.
- **Channel order UNKNOWN** — must appear in every model card.
- **Cross-split duplicate** — TEST metrics for some claims are **POSSIBLE** optimistic/contaminated.
- **venv fragility** (`typing_extensions`) blocked some local recompute in this audit — metrics taken from committed reports and `history.csv`.

---

## Section 11 — Final recommendation

**If responsible for MARINeX ML performance, change in this order:**

1. **First — Evaluation and claims hygiene:** Full **386-scene VAL** for all checkpoint decisions; object-level + look-alike FPR in every table; stop citing 48-scene Dice as “validation performance.” *Why:* Current evidence shows **order-of-magnitude** metric gaps between subset and full VAL.

2. **Second — Look-alike false-positive objective:** Align **pos_weight** to crop prevalence (E5) **or** add **region look-alike classifier** (E8) — **not both in one run**. *Why:* **~89%** of FP pixels are look-alikes; oil-scene metrics already look acceptable.

3. **Third — Dataset integrity v2:** Remove or relabel **byte-identical train/test pair**; audit near-duplicates. *Why:* Confirmed hash collision undermines TEST and external trust.

**Do not start** large architecture search, ensemble training, or LOCKED_TEST tuning until items 1–2 show measured movement on **look-alike FPR** and **global precision at operational recall**.

---

## Appendix A — Metric reference snapshot (REAL_S1 baseline ep14, 386 VAL)

| Quantity | @0.5 | Source |
|----------|------|--------|
| Global Dice | 0.212 | REAL_S1_A2_PRELAUNCH / Round-1 |
| Global precision | 0.127 | same |
| Look-alike FPR | 0.232 | same |
| Oil-scene precision | 0.728 | same |
| AP_grid | 0.1149 | same |

## Appendix B — Files generated by this audit

- `docs/MARINEX_ML_COMPREHENSIVE_DIAGNOSTIC_AUDIT.md` (this file)
- `docs/MARINEX_ML_FINDINGS.csv`
- `docs/MARINEX_EXPERIMENT_COMPARISON.csv`
- `docs/MARINEX_ML_ROADMAP.md`

**Visual failure contact sheet (existing):** `reports/real_s1_visual_audit/worst_false_alarms.png`

**Metric charts (existing, reliable for baseline):** `reports/real_s1_round1/summary.json` threshold tables; Cantarell phase 0.24 sweep under `experiments/ml_v3/phase024_retrospective/`.