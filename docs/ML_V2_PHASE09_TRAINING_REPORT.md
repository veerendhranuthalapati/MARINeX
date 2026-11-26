# ML V2 Phase 0.9 — SOS VV-only controlled training

**Experiment:** `experiments/ml_v2/sos_vv_baseline_seed42/`  
**Scope:** PATCH_LEVEL_SOS_VALIDATION (Sentinel VV-only, seed 42)  
**Status:** **COMPLETED** (early stopping) — 2026-11-09  

Recovery / thermal notes: [ML_V2_PHASE09_RECOVERY_20251109.md](./ML_V2_PHASE09_RECOVERY_20251109.md)

---

## Final result

| Item | Value |
|------|--------|
| **Stop reason** | Early stopping (patience **6**, no `val_loss` improvement since **epoch 3**) |
| **Epochs completed** | **10** (epochs 0–9) |
| **Planned max** | 30 |
| **Wall time (last run segment)** | **5570.8 s** (~1.55 h) |
| **Thermal pauses (last segment)** | **684** (~4439 s paused) |
| **Peak GPU temp (last segment)** | **94°C** (emergency threshold **95°C**) |
| **Production readiness** | **NO** (dual-pol production unchanged) |

---

## Best checkpoint (by validation loss)

**Selected epoch:** **3** (0-based) = display epoch **4**

| Metric @ threshold 0.5 (masked, patch-level) | Value |
|-----------------------------------------------|--------|
| val_loss | **0.5744** |
| val_dice | **0.7822** |
| val_iou | **0.6423** |
| val_precision | **0.7190** |
| val_recall | **0.8575** |
| val_pr_auc | **0.8524** |

**Artifacts**

| File | SHA256 |
|------|--------|
| `checkpoints/checkpoint_best.pt` | `b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468` |
| `checkpoints/checkpoint_last.pt` | `ce0f523866f251d3e3e28c06d89de3fc118bada44342cd5a8bffc275db8703de` |

`checkpoint_last.pt` = **epoch 9** (end of run).

---

## Epoch table (patch-level validation)

| Epoch | train_loss | val_loss | val_dice | val_iou | val_precision | val_recall | val_pr_auc |
|-------|------------|----------|----------|---------|---------------|------------|------------|
| 0 | 0.5778 | 0.6863 | 0.7415 | 0.5892 | 0.6371 | 0.8869 | 0.8411 |
| 1 | 0.5059 | 0.6558 | 0.7659 | 0.6206 | 0.6965 | 0.8507 | 0.8455 |
| 2 | 0.4723 | 0.5784 | 0.7689 | 0.6246 | 0.8224 | 0.7220 | 0.8620 |
| **3** | **0.4417** | **0.5744** | **0.7822** | **0.6423** | **0.7190** | **0.8575** | **0.8524** |
| 4 | 0.4159 | 0.6937 | 0.7560 | 0.6077 | 0.6623 | 0.8804 | 0.8437 |
| 5 | 0.4013 | 0.6527 | 0.7746 | 0.6321 | 0.7033 | 0.8619 | 0.8495 |
| 6 | 0.3966 | 0.5983 | 0.7849 | 0.6459 | 0.7043 | 0.8863 | 0.8571 |
| 7 | 0.3845 | 0.6137 | 0.7089 | 0.5491 | 0.8806 | 0.5933 | 0.8819 |
| 8 | 0.3778 | 0.5978 | **0.7880** | 0.6502 | 0.8143 | 0.7634 | 0.8623 |
| 9 | 0.3597 | 0.6087 | 0.7836 | 0.6442 | 0.7264 | 0.8506 | 0.8506 |

**Note:** Early stopping uses **`val_loss` only** (patience 6). Epoch **8** has higher dice than epoch **3** but did not improve `val_loss`.

---

## Training configuration

- U-Net, **in_channels=1**, base_features **32**
- Batch **2**, workers **0**, AMP **false**
- AdamW lr **1e-3**, cosine schedule
- Loss: masked BCE + 0.5 masked Dice
- SOS train **3354** / val **839** patches
- Thermal: pause **86°C**, resume **80°C**, emergency **95°C**

---

## Limitations

- Metrics are **patch-level SOS validation** only; not scene/geographic generalisation.
- REAL_S1 production threshold **0.70** is **not** assumed applicable.
- Overnight + resume segments merged in `training_result.json` history; epoch 0–2 wall times include long thermal waits from the first overnight segment.

---

_Full machine-readable result: `experiments/ml_v2/sos_vv_baseline_seed42/training_result.json`_  
_Generated 2026-11-09 (post early-stop handoff)_
