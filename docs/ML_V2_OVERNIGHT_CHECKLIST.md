# ML V2 Phase 0.9 — Overnight execution checklist

Complete **human** items, then run machine checks. Do not start training until every **machine** item passes.

## Human (user attestation)

| Item | Done |
|------|------|
| AC connected | ☐ |
| Cooling pad active | ☐ |
| Vents unobstructed | ☐ |
| Laptop fans audible / normal | ☐ |
| Unrelated GPU apps closed (games, browsers with WebGL, other trainers) | ☐ |

## Machine-verified (from repo root)

```powershell
$env:MARINEX_DATA_ROOT = "$env:USERPROFILE\marinex_data"
.\.venv312\Scripts\python.exe scripts\ml_v2_thermal_config_test.py
.\.venv312\Scripts\python.exe scripts\ml_v2_phase09_sos_baseline_train.py --preflight-only
```

| Check | Pass criterion |
|------|----------------|
| Thermal config tests | Exit **0**; policy **86 / 80 / 90**; launch_stable **600s**; resume_stable **300s** |
| Emergency latch | **Absent** (`artifacts/ml_v2/thermal_emergency_latch.json` must not exist) |
| GPU instant temp (preflight) | `cuda_ready_temp: true` (≤ **80°C** snapshot; full launch also requires **10 min** stable inside trainer) |
| Telemetry | `gpu_temp_c` not null |
| VRAM | `vram_free_mib` sufficient for U-Net batch 2 (~preflight JSON) |
| Competing training | No `ml_v2_phase09_sos_baseline_train.py` PID; no `training.lock` unless resuming |
| SOS dataset | `sos_train_count: 3354`, `sos_val_count: 839`, `sos_inventory_ok: true` |
| Mask policy | `mask_policy_version: 0.8.0` |
| Smoke checkpoint | `smoke_checkpoint_verified: true`, SHA256 `92728baf72745eed…` |
| Experiment dir | `experiments/ml_v2/sos_vv_baseline_seed42/` exists; **no** overwrite of `sos_vv_smoke/checkpoint_smoke.pt` |

```powershell
nvidia-smi --query-compute-apps=pid,process_name --format=csv
```

Expect **no** compute process except uvicorn/backend if running (not training).

## Launch sequence (single instance)

1. **Stop** any legacy wait-loop launcher still using the old 78°C PowerShell loop (if present).
2. Terminal A — monitor (read-only):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\ml_v2_live_monitor.ps1
   ```

3. Terminal B — overnight launcher (stability + CUDA smoke + full train inside Python):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\ml_v2_phase09_overnight_launcher.ps1
   ```

4. **Resume** after a safe stop only:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\ml_v2_phase09_overnight_launcher.ps1 -Resume
   ```

## After emergency stop

- Training **does not** auto-restart.
- Inspect `experiments/ml_v2/sos_vv_baseline_seed42/thermal_events.jsonl` and `artifacts/ml_v2/thermal_emergency_latch.json`.
- Clear latch only after physical inspection:

  ```powershell
  .\.venv312\Scripts\python.exe scripts\ml_v2_clear_thermal_latch.py --authorize "your note"
  ```

## Protected artifacts (must not be overwritten)

- `experiments/ml_v2/sos_vv_smoke/checkpoint_smoke.pt`
- `experiments/real_s1/**`, A1/A2 runs, `models/best_model/**`
