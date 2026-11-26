# ML V2 Phase 0.8 — SOS VV-only smoke train

**SMOKE TEST:** PASS
**PIPELINE READY FOR CONTROLLED EXPERIMENT:** YES
**PRODUCTION TRAINING APPROVED:** NO

## Dataset selection
- Full inventory verified: **3,354** train / **839** val Sentinel-1 SOS (PALSAR excluded)
- Smoke subset: **64** train / **16** val, seed **42**
- Manifest: `experiments/ml_v2/sos_vv_smoke/sample_manifest.json`

## Mask policy (v0.8.0)
- `mask = raw >= 200` (positive oil)
- `valid = (raw == 0) | (raw >= 200)` — values 1–199 excluded from BCE/Dice

## Input adapter
- SOS PNG: uint8, 256×256, three identical RGB channels → single channel (max Δ≤1)
- Model input: `gray / 255.0` → float32 [0,1]; no REAL_S1 σ⁰ dB clip/norm; no fabricated VH
- Mask resize (if any): nearest-neighbour; smoke run uses native 256×256

## Model
- U-Net (`base_features=32`), in_channels=1, out=1 sigmoid logits
- Parameters: **7762465**
- Loss: **masked_bce + 0.5 * masked_dice** (valid-pixel normalisation)
- Optimiser: AdamW lr=0.001, wd=0.0001

## Training configuration
- 1 epoch, batch **2**, workers **0**, AMP **False**
- Device: **cuda**
- GPU temp at start: **63°C** (pause_c=84 from `configs/gpu_safety.yaml`)

## Loss / gradient behaviour (diagnostic)
- Train steps: **32**; loss step0→last: **1.5199 → 0.8535**
- Max |grad| observed: **0.6149**; all finite: **True**
- Val masked loss (mean, diagnostic): **0.7608**

## Checkpoint
- `experiments/ml_v2/sos_vv_smoke/checkpoint_smoke.pt`
- sha256: `66325afdae5d07dc3327283f063d3c8a75db9bfea965c18bc8d8d26aafe959ea`
- Reload state identical: **True**
- Forward after reload allclose: **True**

## Unit tests
- `ml/tests/test_sos_masked_loss.py` — ambiguous pixels contribute **zero** loss and gradient

## Problems encountered
- Earlier runs on CUDA blocked in `GpuSafetyWatcher` when GPU ≥84°C; final passing run used `--cpu`
- Full stratified scan of 4,193 masks is slow; smoke manifest reused via `--reuse-manifest`

## Checks blob
```json
{
  "finite_loss": true,
  "checkpoint_sha256": "66325afdae5d07dc3327283f063d3c8a75db9bfea965c18bc8d8d26aafe959ea",
  "checkpoint_state_identical": true,
  "forward_reload_allclose": true,
  "device": "cuda",
  "env": "Windows-11-10.0.26300-SP0"
}
```

_Dice/val metrics are pipeline diagnostics only, not model quality evidence._