# MARINeX Agent Orientation

## 1. Real root and wrong roots

The verified project root is `C:\Users\veere\Desktop\MARINeX` (`git rev-parse --show-toplevel`). `experiments\real_s1`, `reports`, and `.env` all exist there.

Do not treat `C:\Users\veere\Desktop\MARINeX\MARINeX` or `C:\Users\veere\Desktop\MARINeX\copilot-worktrees\` as the project root. Their existence was checked; their classification as session copies rather than the project root is USER-PROVIDED.

From the candidate root, verify it with:

```powershell
$expected = 'C:\Users\veere\Desktop\MARINeX'
$top = git rev-parse --show-toplevel
$top -eq $expected -and (Test-Path .\experiments\real_s1) -and (Test-Path .\reports) -and (Test-Path .\.env)
```

The command must return `True`.

## 2. Branches and history

Verified with `git branch --show-current` and `git log -5 --oneline <branch>` from the project root. Current branch: `backup/2026-12-24-wip`.

| Branch | Last five commits, newest first |
|---|---|
| `backup/2026-12-20-wip` | `82f643e` WIP backup 2026-12-20 (local only); `2c8969f` feat(post_audit): expand campaign gates, C0 thermal supervisor, and eval parity; `dc4c0bd` feat(real_s1): retrain v2 campaign, post-audit orchestration, and eval gates; `b14ddee` feat(real_s1): blob feasibility diagnostics, thermal pacing, and dashboard jobs; `0d8c9fa` feat: Earthdata integration, inference tracks, and investigation UI overhaul |
| `backup/2026-12-24-wip` | `7626d4f` WIP backup 2026-12-24 (local only); `82f643e` WIP backup 2026-12-20 (local only); `2c8969f` feat(post_audit): expand campaign gates, C0 thermal supervisor, and eval parity; `dc4c0bd` feat(real_s1): retrain v2 campaign, post-audit orchestration, and eval gates; `b14ddee` feat(real_s1): blob feasibility diagnostics, thermal pacing, and dashboard jobs |
| `main` | `0939440` fix(real_s1): harden training data path and diagnostics; `8bfa43b` feat(real_s1): real-data training foundation + bounded runtime diagnostics; `e9ab652` feat: add REAL_S1_V1 training foundation; `7fb01ad` Created using Colab; `8f8bf05` Created using Colab |
| `research/restart-2026-12` | `2c8969f` feat(post_audit): expand campaign gates, C0 thermal supervisor, and eval parity; `dc4c0bd` feat(real_s1): retrain v2 campaign, post-audit orchestration, and eval gates; `b14ddee` feat(real_s1): blob feasibility diagnostics, thermal pacing, and dashboard jobs; `0d8c9fa` feat: Earthdata integration, inference tracks, and investigation UI overhaul; `2559429` feat(ml_v3): Phase 0.23 V3.3 fine-tune runner, v33 sampler, and validation gates |

The `backup/*` branches are recovery copies, not branches for merging. This is USER-PROVIDED guidance.

## 3. Frozen evidence — never modify or delete

This preservation rule is USER-PROVIDED. The following run-folder names are the direct child directories verified under `experiments\real_s1`; only names are recorded here:

```text
20261105_a2_hardneg_seed42
a10
a11
a12
a13
a14
a15
a4_cropweight_20261106_seed42
a5_brightness_20261107_seed42
a6_scene_classifier_20261107_seed42
a9
a90
a910
b0_real_s1_unet_seed42
b1_unetpp_real_s1_seed42
chained_diag_final
chained_diag_retry
chained_final_awake
copilot_S0_seed42
copilot_S1_scene_median_seed42
dg_step_b1
dg_step_b2
diag_a_onebatch2
diag_chain1
diag_construct_trace
diag_scan2
diag_scan3
diag_scan4_cpu
e5_posweight26_seed42
full_20261104b_seed42
full_20261104c_seed42
full_20261104_seed42
full_20261105_slow_seed42
m1_smoke_preflight
npz_scan_diag
post_audit_g08_throwaway
restart_S0_control_seed42
rt_diag_a1
rt_diag_a2
rt_diag_a3
run_20261027_1342
run_20261027_1342_cpu
run_20261027_1342_cpu312
stability_tB2_npz_scan
tiny_fg_diag
tiny_fg_diag1
tiny_fg_diag2
tiny_gate
tiny_gate_a1
tiny_gate_dgpu
tiny_gate_driver616
tiny_gate_final
tiny_gate_final2
tiny_gate_g1
tiny_gate_g2
tiny_gate_tdr8
tiny_overfit
tiny_overfit2
tiny_retry
tiny_smoke_1ep
trace_overfit3
trace_overfit4
v2_R0_invalid_sampler
v2_R1
```

Also frozen: `reports\restart_plan_2026-12\` (exists); `reports\dartis\` and `reports\golden_ray_m2\` (not found at the checked outer root or this session worktree); `models\best_model\marinex_unet_v1.pt` and `models\production\metadata.json` (both exist). Treat all REAL_S1 manifests, splits, and caches as frozen (USER-PROVIDED); their active storage locations are UNVERIFIED. Checked candidate paths `ml\data\real\manifests`, `ml\data\real\splits`, and `ml\data\real\caches` do not exist at the outer root.

Do not read, enumerate, score, or use TEST / Part III.

## 4. Current results

- B0: UNVERIFIED — the requested epoch-18 weak real-data precision claim is not established by the available source. `reports\restart_plan_2026-12\PHASE_A_REPORT.md` reports epoch-18 `AP_grid` 0.1067 and a different VAL analysis.
- S0: UNVERIFIED — the requested completion, 10 epochs, best epoch 2, and validation-only status are not established by the available source. `reports\restart_plan_2026-12\STATUS.md`.
- S1: UNVERIFIED — the requested scene precision 0.807 at recall 0.250, 11.5% look-alike scene false alarms, and flagged-fraction AUROC 0.108 are not substantiated by the inspected permitted reports. `reports\restart_plan_2026-12\PHASE_A_REPORT.md` contains a different scene AUROC result.
- 0.80/0.80 target: not reachable on the documented evaluated VAL frontier; `reports\restart_plan_2026-12\PHASE_A_REPORT.md` states that none of its enumerated thresholds reaches even 0.70 precision.
- DARTIS ablation: UNVERIFIED — the requested 5x5/head checkpoint architecture, CV AUROC 0.787, and chance-level coastal classes could not be checked because the named report directory is absent at the checked roots. Source: `reports\dartis\` (not found).
- Golden Ray M2: UNVERIFIED — scene identification, 0.68 footprint overlap, and pending download could not be checked because the named report directory is absent at the checked roots. Source: `reports\golden_ray_m2\` (not found).

## 5. Credentials

Only variable names were checked in `.env`; secret values were not read or recorded. Present names: `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`, `ASF_HYP3_ENABLED`, `COPERNICUS_MARINE_USER`, and `COPERNICUS_MARINE_PASSWORD`. The currents-only purpose of the `COPERNICUS_MARINE_*` names is supported by `scripts\pilots\download_golden_ray_currents.py`; their distinction from CDSE credentials is USER-PROVIDED. Never copy or print secret values.

## 6. Operating rules

- One GPU job at a time; thermal guard pause at 86, resume at 80, hard stop at 90. USER-PROVIDED POLICY.
- Keep at least 5 GB free on `C:`. USER-PROVIDED POLICY.
- Do not push without explicit approval. USER-PROVIDED POLICY.
- Use new output directory names only; never overwrite prior reports. USER-PROVIDED POLICY.

## 7. Start-of-task checklist

From the intended project root, run these checks, then read this file. If any root/path check fails, stop and report it.

```powershell
Get-Location
git rev-parse --show-toplevel
git branch --show-current
git log -1 --oneline
Test-Path .\experiments\real_s1
Test-Path .\reports
Test-Path .\.env
Get-Content .\docs\AGENT_ORIENTATION.md
```
