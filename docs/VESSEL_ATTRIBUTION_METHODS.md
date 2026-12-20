# MARINeX — Vessel Attribution Methods & Formulas

## 1. Spill Event Extraction & Search Window
- Pixel masks are converted to WGS 84 (`EPSG:4326`) GeoJSON polygons/multipolygons via GeoTIFF `ModelTransformation` / `ModelPixelScale`+`ModelTiepoint` (`georef.py`), preserving raw pixel geometry separately.
- Multi-age hypotheses default to `age_hours = [1.5, 4.0, 8.0, 12.0]` (`SpillAgeHypothesis`), yielding query bounds:
  - `t_start_utc = t_acq - (max_age_hours + 2.0h)`
  - `t_end_utc = t_acq + 2.0h`
  - `search_bbox = geodesic_buffer_bbox(slick_bbox, drift_buffer_km + geolocation_unc_km + ais_unc_km)`

## 2. Track Preprocessing, Segmentation & Conservative Interpolation (`VesselTrackService`)
1. Normalize timestamps to UTC, sort chronologically, flag (never silently drop) `duplicate_timestamp`, `invalid_coordinate`, `impossible_sog` (`> 50 kn`), `impossible_position_jump`, `sog_position_mismatch`, and `cog_direction_mismatch`.
2. Split into separate segments when `dt > max_gap_minutes` (default `60 min`) or IMO conflict occurs.
3. Interpolate **only** when `interp_step_minutes (10m) < dt <= max_interp_gap_minutes (30m)` using `motion_aware_hermite` (when valid SOG/COG endpoints exist, clamped against overshoot) or `geodesic_linear`.
4. Every interpolated point carries `is_interpolated=True`, `time_gap_seconds`, `interpolation_method`, and `position_uncertainty_m = clamp(50 + 0.15 * speed_mps * nearest_obs_s, 75, 5000)`.

## 3. Multi-Hypothesis Lagrangian Drift (`LagrangianEnsembleDriftEngine`)
For each age hypothesis $T_h$:
- Ensemble particles ($N = 200$) sample windage $\alpha \sim \mathcal{U}(0.025, 0.038)$, environmental forcing noise $\epsilon \sim \mathcal{N}(0, 0.08^2)\text{ m/s}$, and horizontal diffusion $\sigma_{\text{diff}} = \sqrt{2 D \Delta t}$ ($D = 12\text{ m}^2/\text{s}$):
  $$\mathbf{x}_{k+1} = \mathbf{x}_k \pm \left(\mathbf{u}_{\text{cur}}(\mathbf{x}_k, t_k) + \alpha \mathbf{w}_{10}(\mathbf{x}_k, t_k) + \boldsymbol{\epsilon}\right)\Delta t + \boldsymbol{\eta}_k$$
- Outputs per-hypothesis 95% outer hull, 50% core hull, median centroid, and forward footprint overlap (`iou`, `containment`) from candidate CPA $(x_{\text{CPA}}, t_{\text{CPA}})$ to $t_{\text{acq}}$.

## 4. 7-Component Candidate Ranking (`VesselRankingService`, `attr_v2.0`)
Each component is scored in $[0, 100]$:
- **Spatial ($w=0.28$):** `95.0` if track intersects 95% origin hull (`80.0` if interpolated), else `90.0 * exp(-d_poly_km / 6.0)`.
- **Temporal ($w=0.24$):** `100.0 * exp(-(dt_min / sigma_t)^2)` with $\sigma_t = \max(60\text{ min}, 0.4 \cdot T_h)$; discounted by `0.35` if track misses hypothesis window or `0.80` if interpolated-only.
- **Drift ($w=0.20$, omitted if drift unavailable):** combines forward footprint containment/IoU (`0.55`) with multi-age hypothesis consistency (`0.45`).
- **AIS Quality ($w=0.10$):** `100 * (0.55 * coverage_ratio + 0.25 * (1 - interp_fraction) + 0.20 * max(0, 1 - max_gap_h / 6.0))`.
- **Movement Context ($w=0.06$):** bounded contextual indicator (`30` baseline + dwell, loitering, speed/course changes, repeated passes, GFW events; capped at `100`, never treated as proof of guilt).
- **SAR/AIS Match ($w=0.06$, omitted if SAR unavailable):** `100 * confidence` on SAR match, `35.0` if unmatched.
- **Identity Reliability ($w=0.06$):** `100 * identity_confidence` (IMO + GFW cross-check, penalized on MMSI reuse or conflicts).

The final **investigative ranking score** is the weighted mean over **non-null** components, with deterministic tie-breaking by `(-ranking_score, cpa_km, -ais_quality, mmsi)`.

## 5. Abstention Logic (`AbstentionReason`)
Attribution abstains (`ABSTAINED` / `NO_RELIABLE_CANDIDATE` / `INSUFFICIENT_EVIDENCE`) whenever:
- Upstream tier is `UNVERIFIED_MODEL_DETECTION` (unless explicitly overridden in research mode),
- Georeferencing (`EPSG:4326` / CRS) or UTC acquisition time is missing,
- No AIS observations exist or provider tracks are HTTP `403`-restricted (`AIS_TRACKS_RESTRICTED`),
- Zero candidates intersect the search corridor,
- Top score `< 50.0` or spatial/temporal `< 30.0`, or
- Top-2 vessels tie within `4.0` points (`AMBIGUOUS_TIED_CANDIDATES`).
