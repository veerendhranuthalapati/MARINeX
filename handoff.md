# MARINeX Work Handoff

## Completed work

### REAL_S1 diagnosis
- VAL-only scoring completed for S0/S1 best and last checkpoints on 386 scenes.
- No pixel, object, or scene checkpoint met precision >= 0.80 and recall >= 0.80.
- The primary scene point and full diagnosis are in `reports/restart_plan_2026-12/DIAGNOSIS_080_TARGET.md` in the isolated REAL_S1 worktree.
- No REAL_S1 training, commit, push, GPU training, or TEST/Part III use was performed.

### DARTIS feasibility and ablation
- Verified 3,655 JPG patches and 1,365 XML annotations.
- Created source-grouped 70/15/15 split and five-fold CV with zero source overlap.
- EDA and shortcut ablation identified a material shortcut risk, while standardized CNN models showed evidence beyond brightness in the grouped run.
- Completed CPU-only stability and architecture recovery runs using only DARTIS holdout-train rows.
- Key outputs in DARTIS worktree `C:\Users\veere\Desktop\MARINeX\copilot-worktrees\MARINeX\veerendhranuthalapati-..6b756bbf\reports\dartis`:
  - `DARTIS_FEASIBILITY.md`
  - `DARTIS_GROUPED_SPLITS.json`
  - `DARTIS_SHORTCUT_ABLATION.md`
  - `DARTIS_SHORTCUT_ABLATION_20261221_181729.md`
  - `DARTIS_TRAINING_RUN.md`
  - `DARTIS_TRAINING_RUN.json`
  - `DARTIS_CNN_CENTER640_ZS_SEED42.pt`
  - `DARTIS_ARCH_RECOVERY_20261222_122025.md`
  - `DARTIS_CHECKPOINT_ARCH_CV_20261222_122025.json`
  - `DARTIS_APRIME_20261222_122025.json`

### DARTIS architecture result
- The existing checkpoint architecture loaded strictly with all keys and shapes matching.
- Seed-42 grouped OOF checkpoint-architecture run: AUROC 0.7868; within-source paired D AUROC 0.7598.
- Normalized-global-stat logistic baseline: AUROC 0.6954; within-source paired D AUROC 0.7094.
- No DARTIS holdout test was scored in the architecture recovery run.

### Golden Ray M2
- A worktree report and manifest were produced for M2, but the location-specific search was blocked by missing permitted coordinates.
- The exact pilot coordinate documents were found in outer root `C:\Users\veere\Desktop\MARINeX\docs\pilots`:
  - `GLOBAL_PILOT_AIS_VALIDATION.md`
  - `GLOBAL_PILOT_GO_NO_GO.md`
- Verified incident region: St. Simons Sound, 8 September 2019.
- Regional box from AIS document (line 22): 30.9–31.4 N, 81.1–81.7 W.
- The GO/NO-GO document line 10 names one candidate Sentinel-1 product:
  `S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A`
- It explicitly records a no-go: no slick polygon was verified.
- The 31.12741 N, 81.40332 W point is documented as a vessel-scale radar return, not a verified wreck position or slick boundary.
- M2 outputs:
  - `C:\Users\veere\Desktop\MARINeX\copilot-worktrees\MARINeX\veerendhranuthalapati-..b4d149db\reports\golden_ray_m2\M2_REPORT.md`
  - `C:\Users\veere\Desktop\MARINeX\copilot-worktrees\MARINeX\veerendhranuthalapati-..b4d149db\reports\golden_ray_m2\MANIFEST.json`
- No commit or push was made.

## Environment names found
- `.env`: EARTHDATA_USERNAME
- `.env`: EARTHDATA_PASSWORD
- `.env`: ASF_HYP3_ENABLED
- `.env`: COPERNICUS_MARINE_USER
- `.env`: COPERNICUS_MARINE_PASSWORD

## Open decisions / next steps
1. Do not train REAL_S1 from DARTIS evidence alone.
2. Before a REAL_S1 improvement run, approve a bounded experiment and predefine acquisition-grouped validation, masks, preprocessing, thresholds, and freeze protocol.
3. Before Golden Ray M2 drawing or catalog expansion, obtain/confirm an exact wreck coordinate or authoritative geometry rather than using the vessel radar return or regional box.
4. If a DARTIS holdout is to be scored, it should be one predeclared final evaluation only; prior DARTIS holdout variants were already exposed.
