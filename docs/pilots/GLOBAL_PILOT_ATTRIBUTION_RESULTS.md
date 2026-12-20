# Golden Ray attribution

**NO-GO.** The decision record is `docs/pilots/GLOBAL_PILOT_GO_NO_GO.md`.

The V2 attribution service was not executed.

`SpillEventService.build_search_window` returns no window unless the event has a georeferenced spill bounding box. This scene has a CRS and a geolocation grid, and it does not have a defensible slick polygon. Inventing a box around the bright hull return would treat the ship as the spill and pull that ship into the spatial score. That was not done.

What is already true, and was not used as a score:

- MMSI 538007762 has 402 MarineCadastre positions on 8 September 2019, through 12:26:53 UTC.
- The Sentinel-1 start is 11:25:19 UTC, inside that track.
- IMO 9775816 is an external USCG identity. It is blank on the position messages.
- Identity resolution leaves the ship as `vessel_538007762` with confidence 0.55.

No rank, no seven-factor scores, and no abstention record were produced, because there was no event geometry to submit. A missing polygon is not the same as a completed abstention run.
