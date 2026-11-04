# REAL_S1 CUDA / Runtime-Stability Report

Date: 2026-09-21
Status: **FAIL — native access violations persist; do not start full training.** (Sept 21 entry; see PHASE 8 for the 2026-11-04 full-run attempts.)

## 1. TL;DR

Training on the REAL_S1_V1 real data has been blocked by repeatable **native
access violations** (not Python exceptions). Two distinct fault classes are
now confirmed:

1. **GPU/host Cam V2 instability** — reproducible under a trivial, isolated CUDA
   workload (19 MB allocation) at ~15 s on BOTH tested NVIDIA drivers. Always
   accompanied by an `nvlddmkm` Event 153 (`\Device\Video9 | GPUID: 100`).
2. **CPU-only decode instability** — reproducible native AV during a sequential
   npz decode scan (zipfile member inspection layer), with the dGPU idle, NO
   nvlddmkm event. Faulting module in both classes: `python313.dll`, exception
   `0xc0000005`.

Neither crash is attributable to MARINeX model/data code: the crashing native
frames are interpreter/core-runtime internals while the GPU is faulting at
trivial load far below any compute concern.

## 2. Environment

| Item | Value |
|---|---|
| Host | Windows 11, AMD Ryzen w/ 6 GB RTX 3060 Laptop (hybrid AMD iGPU present) |
| Driver (current) | NVIDIA **572.83** (`Win32 32.0.15.7283`, 14-Mar-25, installed via DDU) |
| Driver (prior) | NVIDIA 576.88 (crashes identical) |
| Python | 3.13.3150.1013 |
| Torch | see earlier session record (CUDA 12.x toolkit runtime; native stack in `torch/cuda/__init__.py:1281 synchronize`) |
| GPU idle temp | 79–89 °C (hot at idle; 875 MiB used by desktop) |
| Data | `C:\Users\veere\marinex_data\processed\sentinel1\cache\*.npz` (3020 verified rows; gates PASS, no leakage) |

## 3. Instrumentation added (scripts/real_s1_train.py)

Additive, per the approved plan. No scientific protocol changed (metrics module,
manifest, splits, LOCKED_TEST, model, loss, normalization, tile=256, threshold=0.5,
frozen artifacts all untouched). `git diff`: +610 / −15.

New infrastructure:
- `TelemetryState` + `GPUTelemetryMonitor` (daemon thread) — every 5–10 s writes
  `logs/gpu_health.jsonl`: epoch/global_step/batch/stage, GPU temp/util/VRAM/
  power, CPU RSS, CUDA alloc/reserved (trainer-snapshot), peak aggregates.
  Sampling failures can never crash training (fully guarded).
- **Non-killing watchdog** — emits `logs/watchdog.jsonl` "diagnose-only" events
  after a configurable stall; NEVER terminates training.
- `--cuda-diagnostics` — `torch.cuda.synchronize()` after forward/loss/backward/
  optimizer_step/checkpoint stages (surfaces async errors at the exact stage,
  then **re-raises**), writes a per-epoch `checkpoints/checkpoint_preeval.pt`
  diagnostic-only snapshot, and logs failure-classification evidence to
  `logs/cuda_faults.jsonl`. On a Python-level crash `logs/runtime_crash.json`
  is written by `main()` with the exception + classification.
- `--cuda-launch-blocking` — sets `CUDA_LAUNCH_BLOCKING=1` before CUDA init.
- `--eval-chunk-size` (default 8), `--eval-sync-every` (default 4),
  `--eval-cooldown-ms` (default 0) — pure execution pacing on
  `evaluate_split`/`_raster_loss`; tiles, stitching and predictions are
  **bit-identical** for any values.
- `HISTORY_COLS` extended with `gpu_temp_c`, `gpu_power_w`; per-run thermal
  summary (`min/max/avg`, peak power/VRAM/CUDA alloc/RSS) logged each epoch and
  at exit.

CLI flags added:
`--telemetry/--no-telemetry --telemetry-interval-s --watchdog-timeout-s
 --watchdog-repeat-s --cuda-diagnostics --cuda-launch-blocking --eval-chunk-size
 --eval-sync-every --eval-cooldown-ms`.

Preserved unchanged: immutable experiment lifecycle, atomic checkpoints,
resume, gates, git/sha hashing, AMP, VRAM budgeting, tiny subset, all three
prior diagnostics (`--diagnostic-one-batch`, `--diagnostic-train-then-eval`,
`--diagnostic-npz-scan`), workers=0 diagnostics.

## 4. Test results (battery A→F; stopped after first failures per plan)

### TEST A — CUDA host hammer (isolated, no MARINeX) — **FAIL**
On driver 572.83, `cuda_host_test.py` (production U-Net, fresh CUDA context,
per-iter sync + temp polling):
- **run3** died at iter **142 / ~15.0 s / 19.4 MB alloc / 600 MB reserved,
  temp 88–89 °C → `nanC` at hang**. Native AV; fresh nvlddmkm **Event 153 at
  12:31:24** (matches crash second). Application Error: `0xc0000005`,
  faulting module `python313.dll`.
- A prior orphaned run (tool timeout) produced Event 153 at **12:29:52** and
  hung >3 min (faulthandler `Timeout (0:00:15)!` pinned in
  `torch/cuda/__init__.py:1281 synchronize`).
- Same deterministic ~15 s / ~19 MB failure was previously observed twice on
  driver 576.88 (PIDs 21912 @ 84 °C with matching 153; 4952 @ 72–74 °C with NO
  153). **Not a thermal threshold** (fails at 72 °C too); the sensor reads NaN
  exactly at the hang; Event 153 sometimes absent despite the AV.

Classification: **CONFIRMED** — host/GPU instability at trivial load,
independent of MARINeX, still present on 572.83.

### TEST B — `--diagnostic-npz-scan` (CPU-only decode) — **FAIL**
`stability_tB2_npz_scan`. Dataset gates PASS (3020 rows, leakage=false).
Telemetry ran (4 samples every 5 s: temp 89→80 °C, util 5→41 %, VRAM 875 MiB,
RSS ~1.6–1.7 GB). Scan crashed with native AV at row **46/1798**
(`R8346860_oil_00255.tif`), in the zipfile member-inspection zone
(`[zip] testzip=...` print), after a faulthandler 15 s stall.
- Application Error **12:34:09**: `0xc0000005`, faulting module `python313.dll`.
- NO nvlddmkm Event 153 at 12:34 (GPU idle). Reproduces the earlier 23:31
  `_read1` AV — a **separate CPU/zipfile-layer fault class**.

Classification: **CONFIRMED** (reproducible CPU-mode AV; evidence: exact row,
member dump, interpreter-level fault).

### TESTS C–F — not run
Per plan (stop and report on failure; full tiny gate / normal training require
A–F to pass first). The GPU-facing tests (one-batch, train-then-eval, tiny GPU
epochs) are expected to hit the TEST A fault within seconds.

## 5. Evidence chain (Event 153 build-up, today)

| Local time | Event | Link |
|---|---|---|
| 11:49:21 | nvlddmkm 153 | idle/desktop window |
| 12:04:37 | nvlddmkm 153 | idle/desktop window |
| 12:29:52 | nvlddmkm 153 | TEST A hang-variant |
| 12:31:16 | App Error 0xc0000005 python313.dll | TEST A run3 crash |
| 12:31:24 | nvlddmkm 153 | TEST A run3 crash |
| 12:34:09 | App Error 0xc0000005 python313.dll | TEST B npz-scan crash (no 153) |

Prior session: 7× 153 in 24 h; no WHEA-Logger, no TDR 4101/4104, no Kernel-Power
41 in the relevant windows; 1889× Event 13 (FECS burst) all inside one hour.

## 6. Diagnostics produced (each a NEW immutable experiment)

- `experiments/real_s1/stability_tB2_npz_scan/` — TEST B artifacts:
  `logs/gpu_health.jsonl`, `logs/training.log` (gates, config, last stage),
  `config.yaml`, `metrics.json`, hashes.
- Host-hammer logs: `%TEMP%\opencode\hammer_run3.{o,e}`, `cuda_host_test.e`.

## 7. Recommendations (short-term, not blocking questions)

1. Triage the TWO fault classes separately:
   - GPU class: run the hammer under a clean driver stack (DDU-clean
     561.x/572.83 studio branch), and strongly consider hardware checks
     (dGPU cooling — idle 79–89 °C — VRAM test, memtest on system RAM).
   - CPU class: rerun the npz-scan (bounded, ~60 rows) in isolation to confirm
     reproducibility; if stable in a longer run, re-examine zipfile/np.load
     thread interaction (workers=0 throughout).
2. Until TEST A passes, treat dGPU as unusable for training; only neutral
   verification (desktop, light DX/VK) is safe.
3. CPU fallback is quantified but impractical for full runs (~8.3 d baseline);
   tiny gate on CPU ≈ 2.3 h remains a valid smoke capability.

Everything above is measured, nothing fabricated; unmeasured values are left null.

## 8. HOST REMEDIATION / ISOLATION

Follow-up isolation executed 2026-09-21 (evidence-only; no fixes claimed).

### 8.1 PHASE 1 — subprocess-isolated NPZ decode forensics (INCIDENT B)

`scripts/diagnostics/npz_stage_isolation.py` (new; the ONLY modified/created source
file) runs decode stages A–G, each in its OWN child subprocess so a native AV in
one stage cannot skip the next. Result on the exact incident target
`R8346860_oil_00255.tif` + its 10 TRAIN-order neighbors (train indexes 41–51):

| Interpreter | Env | Runs | PASS | FAILED | CRASHED | TIMEOUT | SKIPPED |
|---|---|---|---|---|---|---|---|
| Python 3.13.3 (`\.venv`) | numpy 2.2.0, torch 2.14.0+cu126 | 11 files × 7 stages = 77 | 77 | 0 | 0 | 0 | 0 |
| Python 3.12.3 (`\.venv312`) | numpy 2.5.3, torch 2.14.0+cpu | 11 files × 7 stages = 77 | 77 | 0 | 0 | 0 | 0 |

- Raw reports: `experiments/diagnostics/npz_isolation_report_py313.json`,
  `npz_isolation_report_py312.json`; comparison:
  `experiments/diagnostics/npz_isolation_comparison_py313_vs_py312.json`
  (0 mismatches; script sha256 identical `cb6e3bcd…6c548ed`).
- Target raw (identical both interpreters): `[STAGE G] module=scripts.real_s1_train
  function=_load_pair img_shape=(2048,2048,2) img_dtype=float32 mask_shape=(2048,2048)
  mask_dtype=uint8 min=-48.6875 max=10.0`, stderr empty, rc=0.
- **The incident CPU AV was NOT reproduced in bounded isolation, on either
  interpreter.** No per-file or per-member determinism exists in this window.

### 8.2 PHASE 2 — NPZ file integrity (manifest rows 40–50)

Read-only zipfile sweep of `cache/*.npz` for manifest rows 40–50 (8 TRAIN, 2 VAL,
1 TEST): all `testzip=OK`, `img_bytes=16777344`, `mask_bytes=4194432`, no BadZip.
`ALL_INTEGRITY_OK=True`. No evidence of corruption in the neighborhood.

### 8.3 PHASE 3 — host RAM

- Hardware: 2 × 8 GB Micron DDR5-4800 (Channels A/B), 16 GB total.
- Kernel-Power **Event 41 (critical)** present on 17/19/20-Sep-2026 — hard
  reboots coinciding with the crash incidents.
- Application Error **Event 1000 `python313.dll` × 31** in the last days.
- Live `mdsched.exe` pass requires a reboot → **PENDING USER ACTION** (not run).

### 8.4 PHASE 4 — GPU / driver isolation status

- Current: NVIDIA **572.83** (`oem0.inf`), WDDM, RTX 3060 Laptop 6 GB (ASUS ROG
  Zephyrus G15 GA503RM, subsystem `1A5C1043`). Hybrid AMD iGPU present.
- `nvlddmkm` Event 153 confirmed in System log **×20 (7 today**:
  11:06:20, 11:14:58, 11:29:40, 11:49:21, 12:04:37, 12:29:52, 12:31:24**), incl.
  idle/desktop windows.
- OEM availability: ASUS routes this SKU's NVIDIA display driver to
  NVIDIA.com (no ASUS-branded package newer than OEM). NVIDIA's own archive
  still distributes the widely-referenced stable fallback **566.36** (GR branch)
  for RTX 3060 Laptop. Third-party reports link 572.xx-branch issues on RTX
  30-series to black-screen/TDR/Event 153 and recommend DDU rollback to 566.36 —
  EVIDENCE_SUGGESTS for the isolation step, NOT a causal claim.
- Next controlled step (needs user consent + reboot, driver change is a system
  modification): DDU-clean install of 566.36, then re-run the isolated hammer
  (TEST A). **Not executed.**

### 8.5 PHASE 5 — thermal observations

| Window | GPU temp | Note |
|---|---|---|
| Incident telemetry (stability_tB2, CPU-only scan) | 79–89 °C | near-idle (5–41 % util) |
| TEST A hammer run3 | 88–89 °C → sensor NaN at hang | |
| Live idle (post-session) | 69 °C | 31 W / 1 % util |

Causal role of thermals: **UNRESOLVED** — the hammer also failed on the prior
driver at 72–74 °C, so it is not a clean temperature threshold.

### 8.6 PHASE 6 — Python 3.12 MARINeX env smoke (fresh `\.venv312`)

numpy 2.5.3, torch 2.14.0+cpu (`cuda.is_available()=False`, CPU build by
design), scikit-learn 1.9.1, opencv 5.0.0.93, tifffile, pyyaml, requests
(minimum set actually required by the production import chain). One REAL NPZ
decode (`img (2048,2048,2) float16`) and one CPU forward through
`UNetBaseline(2,1)` → `(1,1,2048,2048) float32` both OK. No training run.

### 8.7 Classification (evidence-only)

| Item | Status |
|---|---|
| GPU/host native instability at trivial CUDA load (hammer; fails on 576.88 AND 572.83; Event 153; `0xc0000005 python313.dll`; ~15 s / ~19 MB) | **CONFIRMED** |
| A CPU-side native AV occurred during the in-process npz-scan (row 46, `python313.dll`, no 153) | **CONFIRMED** (event happened) |
| Exact failing stage / per-file determinism of that AV under bounded isolation | **UNRESOLVED** (not reproduced; 11/11 files PASS both interpreters) |
| NPZ file corruption in the tested neighborhood | **NOT SUPPORTED** (Phase 2 integrity OK) |
| 572.83 as cause (vs 576.88 rollback) | **UNRESOLVED** (both fail identically) |
| Thermal causality | **UNRESOLVED** |
| MARINeX code as the crash source | **NOT SUPPORTED** (faulting frames are interpreter internals at trivial load) |

### 8.8 Stop conditions (unchanged, all still FORBIDDEN)

No tiny gate, no full REAL_S1 training, no TEST G, no LOCKED_TEST use — until
host instability is isolated (driver rollback + hammer retest pending).

### 8.9 Requested 8-item return

1. py313 vs py312 NPZ isolation: **identical** — 77/77 PASS each, 0 mismatches,
   no interpreter-visible difference recorded.
2. Exact failing operation: **UNRESOLVED**; the incident AV occurred mid
   `_load_pair` decode (zip-inspection printed, 15 s stall, then AV) and was not
   reproduced per-file in dedicated subprocesses. Suggests in-process
   state/heap/load dependence, not file determinism.
3. Neighbors: do not fail — all 10+target pass under both interpreters.
4. RAM: inventory captured; live diagnostic `mdsched.exe` **PENDING** (reboot).
5. GPU/driver: 572.83; Event 153 ×20 (7 today, incl. idle).
6. Thermal: idle 69 °C now; 79–89 °C during incidents; UNRESOLVED causal.
7. OEM driver availability: ASUS defers to NVIDIA.com; NVIDIA archive fallback
   566.36 available for RTX 3060 Laptop.
8. Recommended next controlled test: DDU → 566.36 → hammer retest (GPU class);
   then bounded npz-scan under `\.venv312` (CPU class). No training until both
   are decided.

Nothing above is a fix or a root-cause claim; every value is measured or an
explicit PENDING/UNRESOLVED marker.

## PHASE 7 — HOST ISOLATION (initial entry; rollback PENDING USER ACTION)

Entry logged 2026-09-21. One variable at a time; no application changes; no
training. This section is extended after the driver rollback is performed.

### 7.0 Baseline (pre-modification capture)

Artifact: `experiments/diagnostics/host_baseline_20260921_171020.json`
(captured 2026-09-21 17:10 local).

| Item | Verified value |
|---|---|
| Windows | Windows 11 Home 25H2, build 10.0.26200 |
| Host | ASUS ROG Zephyrus G15 GA503RM_GA503RM; Ryzen 9 6900HS (8C/16T); 2 × 8 GB Micron DDR5-4800 (15.24 GB usable) |
| Python 3.13 (.venv) | 3.13.3; torch 2.14.0+cu126 (cuda 12.6, cuda_available=True); numpy 2.2.0 |
| Python 3.12 (.venv312) | 3.12.3; torch 2.14.0+cpu (no CUDA by design); numpy 2.5.3 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, `PCI\VEN_10DE&DEV_2520&SUBSYS_1A5C1043&REV_A1` |
| Driver (installed) | **572.83** (`nvidia-smi` = 572.83; `Win32_PnPSignedDriver` = 32.0.15.7283; INF `oem0.inf`) |
| nvidia-smi query | `NVIDIA GeForce RTX 3060 Laptop GPU, 572.83, P5, 73C, 18.08W, 0% util, 1% mem, 708/6144 MiB, sm 217, mem 810, Default compute` |
| SMI CUDA | NVIDIA-SMI reports CUDA Version 12.8 (runtime capability supported) |
| Event 153 (nvlddmkm) | count **21** (7 today: 11:06:20, 11:14:58, 11:29:40, 11:49:21, 12:04:37, 12:29:52, 12:31:24); most recent **12:31:24** |
| Event 1000 (python313.dll) | count **31**; most recent **12:34:09** (TEST B row-46 AV) |
| WHEA-Logger | count **3**: 3× Event 17 (corrected hardware error, PCI Express Root Port, `PCI\VEN_1022&DEV_14BA&SUBSYS_1C521043&REV_00` = AMD Ryzen root port, ASUS) at 00:55:45, 01:03:06, 10:51:57 — corrected (non-fatal), recorded as fact, no causal claim |
| Kernel-Power Event 41 | count **40**; most recent 2026-09-20 10:38:27 |

No logs were cleared; no system modification performed in 7A/7B.

### 7.1 Driver-rollback preparation (PHASE 7B)

- Installed driver re-verified as **572.83**; GPU identity re-verified
  (`VEN_10DE&DEV_2520&SUBSYS_1A5C1043`).
- Candidate: **NVIDIA GeForce Game Ready Driver 566.36 WHQL** (release
  2024-12-05, Windows 10/11 64-bit, 732.91 MB US-English package). NVIDIA's
  official supported-products list explicitly includes **GeForce RTX 3060
  Laptop GPU** (this can be verified on the NVIDIA driver-details page for
  566.36). 566.36 is the next controlled candidate; current driver 572.83 is a
  different package (release 2025-03-18) — the change is a HOST SYSTEM
  MODIFICATION.
- Recovery path recorded: 572.83 Game Ready (WHQL) remains retrievable from
  NVIDIA's archive; current INF `oem0.inf` / version 32.0.15.7283 is
  rollback-able via device-manager/pnputil.
- **ROLLBACK NOT EXECUTED** — requires user-confirmed DDU + reboot. Per
  protocol we STOP here and hand over exact steps (see below).

### 7.2 System RAM diagnostic (PHASE 7H) — PENDING USER ACTION

RAM is **PENDING** (not claimed faulty, not claimed healthy). Exact steps:

1. Save all work. Run `mdsched.exe` (Win+R → `mdsched.exe` → Enter).
2. Choose **"Restart now and check for problems (recommended)"**.
3. Test runs ~20–40 min, then Windows reboots automatically.
4. After reboot, read results with PowerShell:
   `Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-MemoryDiagnostics-Results'} | Select-Object -First 5 TimeCreated,Message`

Do not run the RAM diagnostic and the driver rollback simultaneously (one
variable at a time).

### 7.3 Handoff — exact commands for the user (do NOT auto-run)

Driver rollback (user action; requires reboot). Recommended sequence (only the
user executes):

1. Download **566.36 WHQL** from NVIDIA's official driver page (confirm page
   shows `Driver Version: 566.36`, WHQL, Windows 11). Verify the file is
   `566.36-desktop-win10-win11-64bit-...-whql.exe`.
2. (Optional but recommended) Download Display Driver Uninstaller (DDU)
   v18.x from a reputable source and reboot into Safe Mode.
3. In Safe Mode run DDU → *Clean and restart* (removes 572.83).
4. On return to normal Windows, run the 566.36 installer → **Custom /
   Clean installation**.
5. Reboot again, then confirm: `nvidia-smi` must print `Driver Version:
   566.36` and the GPU must be visible.

After the user confirms the reboot + 566.36, the next steps in this session
will be, in order: PHASE 7C re-baseline → PHASE 7D isolated CUDA hammer retest
(TEST A methodology, unchanged) → PHASE 7E temperature analysis → PHASE 7F
bounded CPU NPZ recheck (77-stage repeat, `.venv312`) → PHASE 7M final
classification + comparison matrix. No MARINeX code is touched and nothing is
tuned to pass.
## PHASE 8 — FULL-RUN ATTEMPTS 2026-11-04 (supervised, `.venv312`, dGPU)

Runner: `scripts/run_real_s1_supervised.ps1` (crash-resume supervisor; resumes
from `checkpoints/checkpoint_last.pt`). Common args: `--epochs 30 --batch-size 2
--no-amp --crops 4 --val-max-scenes 48 --cuda-diagnostics --eval-chunk-size 4
--eval-sync-every 2 --seed 42`. Dataset gates PASS on all attempts (3020 rows,
TRAIN 1798 / VAL 386 / TEST 386 / LOCKED_TEST 450, `leakage_detected=false`).
All times local (IST); telemetry timestamps in the jsonl are UTC.

| Run | Window | Outcome | Evidence |
|---|---|---|---|
| `full_20261104_seed42` att. 1 | 19:56:23–20:00:18 | **native AV** (`Windows fatal exception: access violation`) | stderr: the AV fired *inside* a periodic `faulthandler.dump_traceback_later(15)` dump; main thread had just left `numpy/_format_impl.py:872 read_array` and was in `loss.backward()` (`real_s1_train.py:1405`). No checkpoint written. Att. 2 (`--new`, 20:00:38) was superseded by run b at 20:01; no exit recorded. |
| `full_20261104b_seed42` | 20:01:22–20:41 | epoch 1 completed, then stopped for fixes | `epoch 01/30 train_loss=2.3876 train_iou=0.0673 train_dice=0.1262 val_dice=0.0000 val_iou=0.0000 [2080s]`; sklearn `No positive class found in y_true` → the 48-scene VAL cap (sorted prefix) contained **no foreground**. Telemetry rows all `stage=idle, epoch=0` (monitor was not sharing the trainer's state); GPU 81–97 °C. |
| `full_20261104c_seed42` | 20:41:36–~21:16 | **whole-host hard reset** during epoch-1 validation | `checkpoint_preeval.pt` written 21:15:19 (global_step 3596). Training phase 91–95 °C; validation started 21:15:22 at 96 °C and reached **99–100 °C** (util 69–97 %, 38–41 W); last telemetry 21:16:22, `stage=validation batch=41`. No `checkpoint_last.pt` → not resumable. System log on next boot (2026-11-05 00:52): Kernel-Power **41**, EventLog **6008** ("previous system shutdown at 9:09:50 PM … was unexpected" — earlier than the last telemetry line; 6008 uses the last heartbeat), WHEA-Logger 17 (corrected) at 00:52:15. No nvlddmkm 153 recorded in the 21:10–00:52 window. The supervisor died with the host. |

### 8.1 Code changes made in response (uncommitted at the time of this entry)

- `scripts/real_s1_train.py`
  - periodic faulthandler watchdog dump is **opt-in** (`MARINEX_FAULTHANDLER_WATCHDOG=1`);
    `faulthandler.enable()` stays on for crash-time tracebacks (run a).
  - `--val-max-scenes` now uses `_pick_val_subset`: deterministic, class-stratified
    (largest-remainder), evenly spaced over sample_id order, oil rows with recorded
    `positive_pixels>0` preferred so capped VAL always contains foreground (run b).
    Chosen ids are recorded in `config.yaml: val_sample_ids`. VAL-only; TEST and
    LOCKED_TEST untouched. Note: capped-VAL metrics are **not** full-VAL metrics.
  - `monitor.state = telemetry` so jsonl samples carry real stage/epoch/step (run b).
  - `--device {auto,cpu,cuda}` to force CPU without editing code.
- `ml/data/real/dataset.py`
  - pair cache is always on and a true bounded LRU (was keep-first-64-then-reload).
  - positive-window scan is lazy for >256 items (or `MARINEX_SKIP_POSITIVE_PRECOMPUTE=1`),
    computed from the mask already decoded for the crop, **once per item** — including
    all-zero no_oil/lookalike masks, which previously would have re-read the full
    2048² mask on every crop.
- `scripts/run_real_s1_supervised.ps1` (exit code now captured; starts
  `keep_awake_while.ps1`), `scripts/monitor_real_s1_run.ps1` (repo-root path and
  supervisor pid-file location fixed).

### 8.2 Classification

| Item | Status |
|---|---|
| Run a AV coincides with faulthandler periodic dump | **CONFIRMED** (stack text); causal role **UNRESOLVED** |
| Run b `val_dice=0` caused by foreground-free VAL cap | **CONFIRMED** (sklearn warning; fix verified by unit test, not yet by a real epoch) |
| Run c host reset during sustained 99–100 °C GPU validation | **CONFIRMED** (co-occurrence); thermal causality **EVIDENCE_SUGGESTS**, not proven |
| Epoch-level metrics for a full run | **NOT YET MEASURED** |

### 8.3 Open items before the next full run

1. Thermal: the host reached 100 °C under eval and reset. Options (user decision):
   laptop cooling / power-limit the dGPU, `--eval-cooldown-ms`, or `--device cpu`.
2. `checkpoint_last.pt` is only written after validation, so a crash in eval
   discards the whole epoch (~34 min of training in run c).
3. `psutil` is missing from `.venv312` → telemetry `cpu_rss_mb` is null.
4. Driver rollback (7.1) and RAM test (7.2) remain **PENDING USER ACTION**.

### 8.4 Thermal-safe "slow" mode and resume-at-validation (2026-11-05)

- `--thermal-pause-c / --thermal-resume-c / --thermal-max-wait-s`: training and
  validation block while the telemetry-sampled GPU temperature is >= pause until it
  is <= resume (logged as `[thermal] pause #N`; telemetry stage `thermal_pause`).
- `--train-cooldown-ms`: sleep after every optimizer step. With `--eval-cooldown-ms`
  these are execution pacing only — data order, math and outputs are unchanged.
- `checkpoint_preeval.pt` is now written every epoch (not only under
  `--cuda-diagnostics`) with the epoch's measured train stats. `--resume` with a
  pre-eval snapshot for (last completed epoch + 1) restores it and re-runs only that
  epoch's validation. Verified on CPU (tiny, 1 epoch): the resumed history row was
  identical to the uninterrupted one in every metric column. The supervisor
  resumes when either checkpoint exists.
- Run `full_20261105_slow_seed42` started 2026-11-05 with a cooling pad and
  `--train-cooldown-ms 100 --eval-cooldown-ms 200 --thermal-pause-c 88
  --thermal-resume-c 80` (other args as in PHASE 8). Results: **PENDING EXPERIMENT**.
