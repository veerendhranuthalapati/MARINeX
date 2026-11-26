# Phase 0.9 — Latch diagnosis & recovery (2026-11-09)

## 1. Stop reason (verified)

- **Emergency latch:** `GPU 91 C >= emergency_stop_c 90 C` at `2026-11-09T05:10:26Z` (latched temp **91°C**).
- **thermal_events.jsonl:** multiple `emergency_stop` events at **90–91°C** (not inferred from 74°C idle).
- **Overnight prior:** `max_pause_s` stop at 03:04Z; separate from latest 91°C stops.
- **Peak temp (last child run):** **91°C** (`training_result.json` watcher_stats).
- **Supervisor:** exit **3** (`THERMAL_EXIT_CODE`); state `EMERGENCY_STOP`.
- **Not a false latch.**

## 2. Checkpoints

| File | State |
|------|--------|
| `checkpoint_best.pt` | **Epoch 2 complete** (07:41 local); val dice **0.7689**, val_loss **0.5784** |
| `checkpoint_last.pt` | **Mid-epoch 4** (tensor epoch **3**, **step 37**); emergency save logged at 05:10:26Z |
| `epoch_history.json` | **3** completed epochs (0–2); unchanged |
| Optimiser / scheduler / RNG | Present in `checkpoint_last.pt` |

**Note:** Partial re-run of epoch 4 steps 1–30 at 05:15 did not update `checkpoint_last` on disk; on-disk **step 37** remains authoritative.

## 3. Cooldown / latch

- **74–71°C now:** post-stop idle; satisfies **≤80°C** but a **new** run still needs **300s continuous ≤80°C** after any **86°C pause** (`resume_stable_s`).
- **113 cooling samples:** dashboard history during idle/pause; not proof of completed 5-minute soak.
- Latch cleared: `ml_v2_clear_thermal_latch.py --authorize` after inspection (authorized recovery).

## 4. Recovery actions

- Supervisor **PID 34560** started; trainer entered **PAUSED** (~76°C, cooldown **~53/300s**).
- Resume uses **`checkpoint_last`** mid-epoch; **best metrics reconciled** from `epoch_history` on load.
- **Fix:** step counter now continues from saved step after batch skip (was resetting to step 1).

## 5. Live monitor expectation

- **THERMAL_LATCH** → gone after authorized clear.
- **PAUSED / COOLING** → in-process pause (86°C band); cooldown fields in `thermal_state.json`.
- **RUNNING** → GPU util >0%, steps advancing after cooldown completes.
