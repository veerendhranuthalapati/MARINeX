# REAL_S1_V2 — annotation workflow (unlabeled ASF pilot)

## Scope

ASF catalogue granules in `staging/real_s1_v2/asf/` are **unlabeled**. They must not enter supervised training until a human or published source provides masks.

## Queue layout

- `staging/real_s1_v2/annotation_queue/` — one JSON per granule: reviewer, status, links.
- `staging/real_s1_v2/labels/pending/` — in-progress masks (not verified).
- `staging/real_s1_v2/labels/provenance/` — signed-off provenance records.

## Allowed classes (when labeling)

| class | pixel mask | notes |
|---|---|---|
| oil | foreground = 1 | requires reviewer sign-off |
| look-alike | foreground = 1 only if annotating look-alike pixels | not inferred from ASF metadata |
| sea / background | 0 | |
| ship / non-oil object | optional separate channel or instance list | only if scheme supports it |

## Forbidden

- Pseudo-GT from model predictions presented as human-verified.
- Copying REAL_S1_V1 mask format without radiometry checks on new products.
- Mixing staging files into `raw/sentinel1` (REAL_S1_V1).

## Provenance fields (required on publish)

- `label_source`: HUMAN_VERIFIED | SOURCE_PUBLISHED
- `reviewer_id`, `reviewed_at`
- `confidence`: high | medium | low
- `granule_name`, `sha256` of source raster
- `hy3_product_sha256` if RTC applied

## HyP3 path

Complete `scripts/ml_v2_hyp3_compatibility_report.py` with a local RTC GeoTIFF before drawing masks on processed products.
