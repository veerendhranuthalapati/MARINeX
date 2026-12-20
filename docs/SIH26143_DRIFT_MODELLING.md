# SIH26143 drift modelling

**Implementation:** `backend/app/services/drift/service.py` (`MockDriftService`)

## Equation

\(\mathbf{V}_{drift} = \mathbf{V}_{current} + \alpha \mathbf{V}_{wind} + \mathbf{V}_{wave}\)

Wave term omitted unless provided. Windage \(\alpha\) default 0.032 (configurable per request).

## Integration

Particle advection with Euler steps; turbulent diffusion \(\sigma = \sqrt{2 D \Delta t}\).  
Lat/lon updated via local m/deg metrics (not raw m/s added to degrees).

## Modes

- `HINDCAST` — backward origin inference, uncertainty hull (convex hull GeoJSON)
- `FORECAST` — forward slick dispersion

## Uncertainty

Ensemble particles with deterministic seed (42) in tests.

## Limits

Not a validated operational oil spill model; suitable for triage and SIH software demonstration.