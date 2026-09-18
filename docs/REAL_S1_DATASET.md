# REAL_S1_V1 Dataset

Source collection (Marine Pollution Bulletin 2024; DOI 10.1016/j.marpolbul.2024.116549):

| Part | DOI | Contents | Archive sizes |
|---|---|---|---|
| I  | 10.5281/zenodo.8346860   | 1200 oil images + masks        | images 40.7 GB, masks 6.2 MB |
| II | 10.5281/zenodo.8253899   | 685 no-oil + 685 look-alike + masks | images 2x 22.9 GB, masks <1 MB |
| III| 10.5281/zenodo.13761290  | 150 oil + 150 look-alike + 150 no-oil test + masks | 9.9 GB (LOCKED TEST) |

Record metadata is fetched from the Zenodo API and cached at
`$MARINEX_DATA_ROOT/manifests/zenodo/zenodo_records.json` (URLs are never invented).

## Verified facts (measured 2026-09)
- Images: 2048x2048x2, float32, two bands (VV, VH), Sigma-0 in dB, TIFF.
  One pilot image mined: min −54.12, max +5.55, mean −27.53 dB, all values finite.
- Masks: TIFF; oil-class foreground value 1 / background 0.
- Manifest covers 2570 members (1200 + 685 + 685 + 450).
- no-oil / look-alike masks are all-zero BY DESIGN (see label semantics doc).

## What is measured / pending
| Item | Status |
|---|---|
| Member inventory (all 3 parts) | verified via API + 7z header listing |
| Pilot image subset (first-K) | PENDING EXPERIMENT (needs `fetch_real_s1.py --k 12`) |
| Full-corpus image stats | NOT YET MEASURED (archives not fully downloaded) |
| Georeferencing | COLLECTION IS NOT GEOREFERENCED: no CRS/geotransform emitted |
| Acquisition timestamps | NOT PROVIDED by the collection: manifest `acquisition_time` = null |

## Files
- `data/manifests/REAL_S1_V1.csv` — full member manifest (committed, metadata only).
- `data/splits/real_s1_v1_split.json` — group-aware split (Part III = LOCKED_TEST).
- `configs/datasets/sentinel1_oilspill_real.yaml` — catalog descriptor (remote/local).
- `configs/data/real_s1_v1.yaml` — data-processing specification.