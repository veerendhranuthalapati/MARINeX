# Golden Ray drift

Drift was not run.

The existing hindcast seeds particles on a spill polygon and builds a search window from that polygon’s bounding box. The 8 September 2019 Sentinel-1 VV scene does not show a separable oil slick at St. Simons Sound. The dark water is the sound itself. A bright point target at 31.12741 N, 81.40332 W is a vessel-scale radar return, not an oil outline. No polygon was drawn from it.

Wind (`u10`, `v10`, hourly) and surface currents (`uo`, `vo`, daily, 0.494 m) are on disk for 6–9 September 2019. They stay in separate files. The NetCDF reader fills a missing pair with 0.0, so neither file was passed in alone, and no calm-ocean field was invented.

Age hypotheses remain the existing defaults, 1.5, 4, 8 and 12 hours. They were not executed.
