# MARINeX Real-Data Architecture (REAL_S1_V1 + MARINECADASTRE_AIS_V1)

## Storage contract
Everything large is OUT of git. Resolve the data root from env:

| Role | Path |
|---|---|
| Local master root | `$MARINEX_DATA_ROOT` (default `<home>/marinex_data`) |
| Colab root | `/content/drive/MyDrive/MARINeX` (`MARINEX_DATA_ROOT` set in notebook) |

Layout under the root:

```
raw/sentinel1/<zenodo_record_id>/     # mask archives (full), pilot images (subset)
raw/ais/                              # source files (e.g. AIS GeoParquet day)
processed/sentinel1/                  # tiles / normalized arrays (cache)
processed/ais/partitions/             # cleaned, partitioned Parquet
manifests/zenodo/                     # zenodo_records.json + *.members.json listings
cache/                                # transient partials
```

`ml/data/real/storage.py` owns this; `storage.abspath(rel)` / `storage.rel(path)` make
manifests portable (repo-committed CSVs store root-relative paths only).

## Acquisition strategy (S1)
The three Zenodo image archives are SOLID 7z files of 22.9-40.7 GB — never download
one wholesale on a dev host. `ml/data/real/zenodo.py`:

1. reads archive headers via HTTP Range (`RangeReadFile`)
2. enumerates members (`py7zr.SevenZipFile(rf).getnames()`)
3. subset-extracts a deterministic first-K per single-class archive

Full-archive strategy for Colab: extract all archives once into Drive
(`REAL_S1_V1/raw/`), then re-use the same manifest/split/audit toolchain.

## Verification chain
`fetch_real_s1.py --list-only` → `fetch_real_s1.py --k N`
→ `build_real_s1_manifest.py` → `verify_real_s1.py` → `validate_real_s1_pairs.py`
→ `inspect_real_s1.py` → `split_real_s1.py` → `audit_real_s1.py`.

Checksum policy: Zenodo md5 (whole archive) is authoritative for downloaded archives;
sha256 is recorded ONLY for files actually written to disk. Everything else null.

## AIS (MarineCadastre)
Sources and schema in `docs/MARINECADASTRE_AIS.md`. Target: one GeoParquet day
(2024-12-25, ~178 MB) → validate → normalize → partition → DuckDB benchmark →
incident→candidate-track query contract.

## What is NOT yet built (planned next)
- `ml/data/real/preprocess.py` (percentile norm / 256px tiling, TRAIN-only stats)
- `ml/data/real/dataset.py` (RealS1Dataset torch loader over manifest + split CSV)
- `ml/data/real/ais.py` (MarineCadastre ingestion/validation/partition/query)
- real-image training runs (explicitly deferred: NOT YET MEASURED)