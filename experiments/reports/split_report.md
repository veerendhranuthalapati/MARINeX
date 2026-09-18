# REAL_S1_V1 Split & Leakage Report

- generated: 2026-09-17T13:15:40+00:00
- strategy: group_aware_parent_scene
- grouping: each 2048x2048 image product is the atomic grouping unit; true acquisition scene identity is not provided by the dataset
- Part III policy: LOCKED_TEST (10.5281/zenodo.13761290) never used for fitting/tuning
- random seed: 42

## Split membership (image products)

| split | images | classes |
|---|---|---|
| train | 1798 | {'oil': 851, 'lookalike': 478, 'no_oil': 469} |
| val | 386 | {'no_oil': 115, 'oil': 184, 'lookalike': 87} |
| test | 386 | {'oil': 165, 'lookalike': 120, 'no_oil': 101} |
| locked_test | 450 | {'lookalike': 150, 'no_oil': 150, 'oil': 150} |

## Leakage audit

- parent-scene group overlap train x val x test: 0 (assert_no_leakage PASS)
- locked test contamination: 0
- audit artifact: artifacts\real_s1\REAL_S1_V1_LEAKAGE_AUDIT.md

```
# REAL_S1_V1 LEAKAGE AUDIT

**VERDICT: PASS**

- generated: 2026-09-17T13:15:01.414171+00:00
- split strategy: group_aware_parent_scene
- grouping: each 2048x2048 image product is the atomic grouping unit; true acquisition scene identity is not provided by the dataset
- locked test: LOCKED_TEST (10.5281/zenodo.13761290) never used for fitting/tuning

## Split membership

| split | samples | classes |
|---|---|---|
| train | 1798 | {'oil': 851, 'lookalike': 478, 'no_oil': 469} |
| val | 386 | {'no_oil': 115, 'oil': 184, 'lookalike': 87} |
| test | 386 | {'oil': 165, 'lookalike': 120, 'no_oil': 101} |
| locked_test | 450 | {'lookalike': 150, 'no_oil': 150, 'oil': 150} |

## Group overlap (parent_scene_id)

- train x val : 0
- train x test: 0
- val  x test : 0
- locked vs train/val/test contamination: 0

## Pair validation

- pairs checked: 36
- invalid pairs: 0

## Content duplicates (sha256, downloaded pilot)

- duplicate groups: 0
  (none)

## Verification status

- verified: 36
- not_downloaded: 2534
- locked_not_downloaded: 450
```

## Classes present in downloaded pilot per split

| split | classes (pilot, downloaded) |
|---|---|
| TRAIN | 0 files, {} |
| VAL | 0 files, {} |
| TEST | 0 files, {} |

## Verdict

- deterministic, group-aware, locked-test-isolated: PASS
- all TRAIN/VAL/TEST pilot images in exactly one split: PASS
- true acquisition-scene identity recovery: NOT YET MEASURED (dataset exposes no CRS/scene IDs)
