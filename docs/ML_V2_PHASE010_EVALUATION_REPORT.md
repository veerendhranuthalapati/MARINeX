# ML V2 Phase 0.10 — Post-training checkpoint & performance audit

**Experiment:** `experiments/ml_v2/sos_vv_baseline_seed42/`  
**Scope:** PATCH_LEVEL_SOS_VALIDATION (SOS Sentinel VV-only, mask policy **0.8.0**)  
**Date:** 2026-11-09  
**Training reference:** [ML_V2_PHASE09_TRAINING_REPORT.md](./ML_V2_PHASE09_TRAINING_REPORT.md)

No retraining was performed. Checkpoints and training artifacts were read only.

---

## 1. Preservation verification

| Artifact | SHA256 | Matches `training_result.json` |
|----------|--------|-------------------------------|
| `checkpoints/checkpoint_best.pt` | `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468` | **Yes** |
| `checkpoints/checkpoint_last.pt` | `ce0f523866f251d3e3e28c06d89de3fc118bada44342cd5a8bffc275db8703de` | **Yes** |
| `experiments/ml_v2/sos_vv_smoke/checkpoint_smoke.pt` | `92728baf72745eeddf5fa0e694d499463b40b9f20e916b51acaa4a59875a8a52` | **Yes** (unchanged) |

- **Extra `.pt` files** under the experiment tree: **none** (search excluded `checkpoint_best.pt` / `checkpoint_last.pt`).
- `training_manifest.json`, `training_result.json`, `history.csv`, and checkpoints were **not modified** by this phase.
- Audit outputs are under `experiments/ml_v2/sos_vv_baseline_seed42/phase010_audit/` only.

**Checkpoint metadata note:** `checkpoint_best.pt` stores `epoch: 3` (weights from end of epoch 3) while `best_epoch` in the payload still reads **2** (stale field from an earlier resume). Re-inference metrics match epoch **3** validation rows in `training_result.json`, confirming the saved weights are the true best-by-`val_loss` model.

---

## 2. Checkpoint comparison (epoch 3 vs epoch 8)

### Epoch 3 — best validation loss (on disk)

| Metric @ 0.5, masked | Phase 0.9 log | Phase 0.10 re-audit |
|----------------------|---------------|---------------------|
| val_loss (mean BCE+Dice) | 0.5744 | — |
| Dice | 0.7822 | **0.7822** |
| IoU | 0.6423 | **0.6423** |
| Precision | 0.7190 | **0.7190** |
| Recall | 0.8575 | **0.8575** |
| PR-AUC | 0.8524 | **0.8524** |

Source checkpoint: `checkpoint_best.pt` only.

### Epoch 8 — highest validation Dice (training log only)

| Metric @ 0.5 (from `training_result.json`) | Value |
|--------------------------------------------|--------|
| val_loss | 0.5978 |
| **Dice** | **0.7880** |
| IoU | 0.6502 |
| Precision | 0.8143 |
| Recall | 0.7634 |
| PR-AUC | 0.8623 |

**Epoch-8 weights on disk:** **NOT AVAILABLE.** Training retained only rolling `checkpoint_last.pt` (final epoch **9**) and `checkpoint_best.pt` (epoch **3**). No per-epoch snapshots, emergency copies, or alternate filenames were found.

**Side-by-side re-evaluation of epoch 8:** **Not performed** (no weights to load). Reported epoch-8 numbers remain the logged patch-level validation from Phase 0.9 only.

**Qualitative trade-off (from logged confusion counts, not re-run):**

| Epoch | FP pixels | FN pixels | Interpretation |
|-------|-----------|-----------|----------------|
| 3 | 6,538,959 | 2,780,115 | Higher recall, more false alarms |
| 8 | 3,397,725 | 4,616,743 | Higher precision, more missed oil |

---

## 3. Threshold analysis (`checkpoint_best.pt`, SOS val only)

- **839** validation patches, identical preprocessing and valid-pixel mask (ambiguous pixels excluded).
- **46** thresholds from **0.05–0.96** (step 0.02).
- **No locked test** data used.

Artifacts:

- `phase010_audit/plots/threshold_curves.png` — PR curve, Dice/IoU/precision/recall/FPR vs threshold.
- `phase010_audit/threshold_curve.csv` — full numeric curve.

### Operating points (patch-level, masked)

| Goal | Suggested threshold | Dice | IoU | Precision | Recall |
|------|---------------------|------|-----|-----------|--------|
| **Training default** | **0.50** | 0.7819 | 0.6420 | 0.719 | 0.858 |
| **Peak Dice/IoU on curve** | **~0.55** | 0.7827 | 0.6430 | 0.733 | 0.840 |
| Balanced (mid-high precision) | ~0.60 | 0.7822 | 0.6423 | 0.745 | 0.824 |
| Higher precision (fewer FP) | ~0.65–0.70 | 0.78–0.78 | 0.64–0.63 | 0.76–0.77 | 0.80–0.78 |
| Higher recall (more detection) | ~0.35–0.40 | 0.78 | 0.63–0.64 | 0.68–0.69 | 0.89–0.90 |

**Recommendation:** Keep **0.50** as the documented baseline (matches early stopping and Phase 0.9 reporting). For patch-level workflows that prefer slightly fewer false positives at moderate recall cost, **0.55** is the best Dice on this validation sweep (+0.0005 Dice vs 0.50). These are **validation-only** trade-offs; do not treat as scene-level or geographic generalisation.

### Error visualisation (threshold 0.50)

- `phase010_audit/plots/error_<sample_id>.png` — top FP/FN examples.
- False positives highlighted in red, false negatives in blue (valid pixels only).

---

## 4. Error analysis gallery

Per-patch examples (input VV, GT on valid mask, pred@0.5, overlay, FP/FN map):

| Category | Sample IDs | Path pattern |
|----------|------------|----------------|
| Correctly detected oil | 0, 10, 101 | `phase010_audit/gallery/correct_oil_*.png` |
| Missed oil (high FN) | 661, 217, 49 | `gallery/missed_oil_*.png` |
| False-positive heavy | 705, 261, 81 | `gallery/false_positive_*.png` |
| Difficult boundaries | 620, 198, 63 | `gallery/difficult_boundary_*.png` |
| Empty / low foreground | 107, 122, 126 | `gallery/empty_or_negative_*.png` |

**Observed limitations (qualitative):**

- Bright speckle and shore-adjacent texture drive many FPs at 0.5.
- Thin or fragmented oil fingers contribute to FNs, especially when recall-oriented thresholds are not used.
- Epoch-3 checkpoint favours **recall over precision** vs epoch-8 log (more FN in trade-off space at 0.5 would shift if epoch-8 weights were available).

---

## 5. Thermal audit (Phase 0.9 full event log)

Source: `thermal_events.jsonl` (2,320 events) + `training_result.json` watcher stats (final child segment).

| Metric | Value |
|--------|--------|
| **Peak GPU temperature** | **94°C** (watcher max, final segment) |
| **90°C reached?** | **Yes** (90–91°C on emergency stops; peak 94°C between checks) |
| **Pause starts** | 814 |
| **Resumes** | 805 |
| **Emergency stops** | 6 (5× temp ≥90°C at **90°C policy**; 1× `max_pause_s` 900s timeout) |
| **Approx. time in pause intervals** (pause_start→resume) | **~35,608 s** (~9.9 h) across full log |
| **Final segment paused time** | 4,439 s (684 pauses per `training_result.json`) |
| **Policy during final training segment** | pause **86** / resume **80** / emergency **95** |
| **Policy during earlier emergencies** | emergency **90°C** (see event `detail` strings) |

**Emergency threshold used in production of metrics:** mixed — overnight and recovery runs used **90°C**; the completed child run that produced epochs 3–9 recorded **95°C** in `watcher_stats`.

**Root causes of repeated thermal events:**

1. Temperature is sampled **between training batches**; load can push **86→90+°C** inside a step before pause engages.
2. Laptop RTX 3060 thermals + batch-2 U-Net training at sustained utilisation.
3. Documented **duplicate trainer processes** during recovery (Phase 0.9 recovery doc), amplifying heat and pause churn.

**Config action (Phase 0.10):** `configs/gpu_safety.yaml` **emergency_stop_c** restored to **90°C** (project default). Other limits unchanged (pause 86, resume 80, `resume_stable_s: 0`).

---

## 6. Final assessment

### Best checkpoint recommendation

Use **`checkpoints/checkpoint_best.pt`** (epoch **3** weights, best `val_loss` **0.5744**) as the Phase 0.9 SOS VV baseline reference. Re-audit confirms bitwise-stable metrics vs training validation.

### Highest-Dice checkpoint

**Not preserved on disk.** Highest logged validation Dice (**0.7880**, epoch **8**) cannot be re-inferred or reconstructed; only historical metrics in `training_result.json` apply.

### Threshold recommendation

**Default 0.50** for continuity with training and reporting; optional **0.55** on the same validation split if slightly higher precision is desired without a large Dice change.

### Model limitations

- **VV-only**, SOS patch corpus — not REAL_S1 dual-pol production.
- Metrics are **patch-level**; no scene grouping or geographic holdout claims.
- Single seed (42); no ensembling or calibration on locked test.
- Thermal-constrained training may have added noise to later epochs (epochs 4–9 did not beat epoch-3 `val_loss`).

### Next experiment proposal (Phase 0.11+, no training in 0.10)

1. **Epoch snapshot policy** — save `checkpoint_epoch_{k}.pt` or rolling top-k by `val_loss` and by Dice to enable post-hoc comparisons (e.g. epoch 8 vs 3).
2. **Operating-point sign-off** — fix threshold on validation only, then evaluate on a **held-out SOS test split** if/when defined (not locked REAL_S1 Part III).
3. **Dual-pol / REAL_S1 adapter** — separate experiment track; do not overwrite SOS smoke or Phase 0.9 best checkpoint.
4. **Thermal hygiene** — single supervisor process, optional smaller batch or gradient accumulation to reduce inter-batch spikes.

---

## Artifacts

| Item | Location |
|------|----------|
| Audit script (read-only) | `scripts/ml_v2_phase10_sos_audit.py` |
| Machine summary | `experiments/ml_v2/sos_vv_baseline_seed42/phase010_audit/phase010_summary.json` |
| Threshold CSV | `…/phase010_audit/threshold_curve.csv` |
| Plots & gallery | `…/phase010_audit/plots/`, `…/gallery/` |

---

_Generated 2026-11-09 — Phase 0.10 complete; no new training runs._
