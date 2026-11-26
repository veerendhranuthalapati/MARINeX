# ML V2 Phase 0.7 — Ground truth & GlobalOSD pilot

**Training:** disabled

## GO / NO-GO

- **sos vv only pilot training:** CONDITIONAL_GO — after mask policy sign-off + adapter
- **sos scene generalisation claims:** NO-GO until per-patch scene IDs or LOSO measured
- **globalosd supervised segmentation:** NO-GO — centroids only, no rasters
- **globalosd classification training:** CONDITIONAL_GO — after patch retrieval pilot at scale
- **expanded dualpol training:** NO-GO — awaiting REAL_S1 full extract + disk

## SOS lineage & leakage

- **4,193-row lineage CSV** (hashes; no embedded scene/crop): `raw/deep_sar_sos/reports/phase07/sos_sentinel_lineage.csv`
- **7 literature granules** (Persian Gulf, Aug 2017) — per-patch mapping **not in archive**
- **839** numeric IDs in both train & val → **different pixels** (not duplicate files)
- **Scene leakage:** all 7 parent scenes likely represented in **both** splits (patch 8:2 design) — do **not** claim scene-held-out generalisation on official val
- **7-fold LOSO:** recommended when per-patch scene IDs available; **NOT YET MEASURED**

## Mask policy (proposed, frozen — source masks unchanged)

- **4,193** masks analysed; thresholds **1 / 64 / 128 / 200 / 254** on all sentinel pairs
- Mean FG fraction: **0.313** (T≥1) → **0.306** (T≥200) → **0.304** (T≥254); intermediate values consistent with **interpolation/aug edges**
- **Proposed rule:** foreground `mask ≥ 200`; ambiguous `(0,200)` excluded or ablated; policy file + threshold grids under `reports/phase07/mask_threshold/`

## GlobalOSD pilot

- **100 records** (50 positive / 50 negative): `staging/real_s1_v2/globalosd_pilot/globalosd_pilot_100.csv`
- **ASF scene association:** **100/100** with ±7 day window and 0.35° bbox (metadata only; **no granule downloads**)
- Geometry: **Point** (shape type 1); global bbox lat −56°…81°, lon −180°…180°
- **Segmentation:** **NO-GO** from catalogue — centroids + class label, not slick polygons
- **Classification / weak supervision:** feasible after chip extraction at centroid

## REAL_S1 storage

- C: free **16.59 GB** | extract est **106.4 GB**
- NO full extract on C: while free < 80 GB. Use external SSD or Colab; extract to `raw/sentinel1_full/`; quarantine Part III to `raw/sentinel1_locked/`; preserve 36 pilot paths.

Full JSON: `artifacts/ml_v2/PHASE07_GROUND_TRUTH.json`