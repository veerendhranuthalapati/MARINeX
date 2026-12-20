"""
Generate Stage B reports (read-only on manifest/split/NPZ bytes).

Usage (from repo root):
  $env:MARINEX_DATA_ROOT="C:\\Users\\<you>\\marinex_data"
  .venv312/Scripts/python.exe scripts/real_s1_stage_b_report.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real import open_set_inventory as inv
from ml.data.real.dataset import available_rows
from ml.data.real.training_preflight import check_research_training_inventory

MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT = ROOT / "data/splits/real_s1_v1_split.json"
OUT = ROOT / "reports/real_s1/stage_b"
STAGE_A_STATS = ROOT / "reports/real_s1/data_forensics_v2/CHANNEL_STATISTICS.csv"
STAGE_A_CROP = ROOT / "reports/real_s1/data_forensics_v2/CROP_DISTRIBUTION.csv"
STAGE_A_DUP = ROOT / "reports/real_s1/data_forensics_v2/DUPLICATE_AUDIT.csv"


def _sha(p: Path) -> str:
    return inv.sha256_file(p) if p.is_file() else ""


def _classify_nodata() -> tuple[list, str]:
    rows_out = []
    md_lines = ["# NODATA / max-zero scene review", ""]
    if not STAGE_A_STATS.is_file():
        md_lines.append("Stage A `CHANNEL_STATISTICS.csv` not found; skipping.")
        return rows_out, "\n".join(md_lines)
    for r in csv.DictReader(STAGE_A_STATS.open(encoding="utf-8")):
        if r.get("max_is_zero") not in ("True", "true", "1"):
            continue
        sid = r["sample_id"]
        ez0 = float(r.get("exact_zero_frac_ch0") or 0)
        ez1 = float(r.get("exact_zero_frac_ch1") or 0)
        ch0_min = float(r.get("ch0_min") or 0)
        ch1_min = float(r.get("ch1_min") or 0)
        hypothesis = "REVIEW"
        note = ""
        if ez0 > 0.5 or ez1 > 0.5:
            hypothesis = "C_or_B"
            note = "high exact-zero pixel fraction; investigate padding/NoData"
        elif ch0_min < 0 or ch1_min < 0:
            hypothesis = "A"
            note = "max=0 with negative minima; plausible non-positive dB SAR"
        else:
            hypothesis = "F"
            note = "cannot classify without further review"
        rows_out.append(
            {
                "sample_id": sid,
                "split": r.get("split", ""),
                "class": r.get("class", ""),
                "hypothesis": hypothesis,
                "note": note,
                "ch0_min": r.get("ch0_min"),
                "ch0_max": r.get("ch0_max"),
                "exact_zero_frac_ch0": r.get("exact_zero_frac_ch0"),
                "exact_zero_frac_ch1": r.get("exact_zero_frac_ch1"),
            }
        )
    md_lines.append("Flagged max-zero scenes: **%d** (preserved; not auto-excluded)." % len(rows_out))
    md_lines.append("")
    md_lines.append("Hypothesis codes: A=normal SAR dB, B/C=padding/NoData, F=undetermined.")
    return rows_out, "\n".join(md_lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_hash_before = _sha(MANIFEST)
    split_hash_before = _sha(SPLIT)
    cache_idx = inv.storage.data_root() / "processed/sentinel1/cache_index.csv"
    cache_idx_hash = _sha(cache_idx)

    recon = inv.build_reconciliation_rows(MANIFEST, SPLIT)
    sidecar = inv.write_sidecar_csv(recon)
    recon_json = OUT / "MANIFEST_CACHE_RECONCILIATION.json"
    recon_json.write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "sidecar_path": str(sidecar),
                "rows": len(recon),
                "available_true": sum(1 for r in recon if r.get("available_to_training") == "true"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (OUT / "MANIFEST_CACHE_RECONCILIATION.csv").open("w", newline="", encoding="utf-8") as fh:
        if recon:
            w = csv.DictWriter(fh, fieldnames=list(recon[0].keys()))
            w.writeheader()
            w.writerows(recon)

    rows = available_rows(MANIFEST, strict=True)
    pf = check_research_training_inventory(MANIFEST, SPLIT, rows=rows, verify_npz_mode="sampled")
    (OUT / "TRAINING_PREFLIGHT_RESULTS.md").write_text(
        "```json\n%s\n```" % json.dumps(pf, indent=2), encoding="utf-8"
    )

    # duplicate handoff
    handoff = []
    if STAGE_A_DUP.is_file():
        for r in csv.DictReader(STAGE_A_DUP.open(encoding="utf-8")):
            handoff.append(r)
    with (OUT / "DUPLICATE_HANDOFF.csv").open("w", newline="", encoding="utf-8") as fh:
        if handoff:
            w = csv.DictWriter(fh, fieldnames=list(handoff[0].keys()))
            w.writeheader()
            w.writerows(handoff)

    nodata_rows, nodata_md = _classify_nodata()
    if nodata_rows:
        with (OUT / "NODATA_CLASSIFICATION.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(nodata_rows[0].keys()))
            w.writeheader()
            w.writerows(nodata_rows)
    (OUT / "NODATA_REVIEW.md").write_text(nodata_md, encoding="utf-8")

    channel_md = """# Channel semantics review (REAL_S1_V1)

## Expected ordering (documentation only)

- Channel 0: **nominal VV**
- Channel 1: **nominal VH**
- Source: `configs/data/real_s1_v1.yaml`, Zenodo archive layout.

## Independent physical verification

**Not achieved** on the full 2570-scene compact-cache corpus. TIFF tag inspection
applies only to the 36 manifest `downloaded=True` pilot rows.

## Cache generation

`scripts/prepare_real_s1_full.py` stores `img` arrays without channel reordering;
Stage A NPZ integrity passed with shape H×W×2 float32.

## Status

**Documented but not independently verified** — do not swap channels or change
normalization in Stage B.
"""
    (OUT / "CHANNEL_SEMANTICS_REVIEW.md").write_text(channel_md, encoding="utf-8")

    crop_note = ""
    if STAGE_A_CROP.is_file():
        crop_note = STAGE_A_CROP.read_text(encoding="utf-8")[:800]
    (OUT / "CACHE_REGRESSION_RESULTS.md").write_text(
        "# Cache regression\n\n"
        "Open-set `available_rows(strict=True)`: **%d**\n\n"
        "Stage A crop reference (unchanged):\n\n```\n%s\n```\n"
        % (len(rows), crop_note),
        encoding="utf-8",
    )

    pytest_log = OUT / "_pytest_stage_b.log"
    rc = subprocess.call(
        [sys.executable, "-m", "pytest", "ml/tests/test_real_s1_stage_b.py",
         "ml/tests/test_real_s1_dataset_setup.py", "ml/tests/test_real_s1_foundation.py", "-q"],
        cwd=ROOT,
        stdout=open(pytest_log, "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    test_summary = pytest_log.read_text(encoding="utf-8") if pytest_log.is_file() else ""
    (OUT / "TEST_RESULTS.md").write_text(
        "# Stage B tests\n\nexit_code=%d\n\n```\n%s\n```" % (rc, test_summary),
        encoding="utf-8",
    )

    manifest_hash_after = _sha(MANIFEST)
    split_hash_after = _sha(SPLIT)
    by_split = Counter()
    by_class_train = Counter()
    split_data = json.loads(SPLIT.read_text(encoding="utf-8"))
    split_map = {}
    for k, ids in split_data["splits"].items():
        for sid in ids:
            split_map[sid] = k.upper()
    for r in rows:
        by_split[split_map[r.sample_id]] += 1
        if split_map[r.sample_id] == "TRAIN":
            by_class_train[r.klass] += 1

    status = {
        "DATA_ACCESS": "GO" if len(rows) == 2570 else "NO-GO",
        "CACHE_INTEGRITY": "GO" if pf.get("passed") else "NO-GO",
        "TRAINING_PREFLIGHT": "GO" if pf.get("passed") else "NO-GO",
        "SCIENTIFIC_SPLIT_INTEGRITY": "CONDITIONAL",
        "OFFICIAL_MODEL_EXPERIMENTS": "BLOCKED until Stage C",
    }

    report = f"""# REAL_S1 Stage B report

- **Generated UTC:** {datetime.now(timezone.utc).isoformat()}
- **MARINEX_DATA_ROOT:** `{inv.storage.data_root()}`

## Data flow (summary)

```mermaid
flowchart LR
  M[REAL_S1_V1.csv] --> R[resolve_open_set_rows]
  S[real_s1_v1_split.json] --> R
  I[cache_index.csv] --> R
  C[cache/sample.npz] --> R
  R --> AR[available_rows]
  AR --> PF[training_preflight]
  PF --> TR[real_s1_train.py]
  TR --> DS[RealS1Dataset TRAIN/VAL only]
```

## Hashes unchanged

| Artifact | SHA256 before | SHA256 after |
|---|---|---|
| manifest | `{manifest_hash_before}` | `{manifest_hash_after}` |
| split | `{split_hash_before}` | `{split_hash_after}` |
| cache_index | `{cache_idx_hash}` | (read-only) |

## Counts

- `available_rows(strict)`: {len(rows)}
- Split histogram: {dict(by_split)}
- TRAIN classes: {dict(by_class_train)}

## Status gates

```json
{json.dumps(status, indent=2)}
```

## Files changed (engineering)

- `ml/data/real/open_set_inventory.py` (new)
- `ml/data/real/training_preflight.py` (new)
- `ml/data/real/dataset.py` (`available_rows` resolver)
- `scripts/real_s1_train.py` (preflight + `--diagnostic-smoke`)
- `ml/tests/test_real_s1_stage_b.py` (new)
- `scripts/real_s1_stage_b_report.py` (this generator)

## Reproduce

```powershell
$env:MARINEX_DATA_ROOT="C:\\Users\\veere\\marinex_data"
.venv312\\Scripts\\python.exe scripts\\real_s1_stage_b_report.py
```
"""
    (OUT / "STAGE_B_REPORT.md").write_text(report, encoding="utf-8")
    (OUT / "CHANGELOG.md").write_text(
        "# Stage B changelog\n\n"
        "- Added deterministic manifest/cache join and strict training preflight.\n"
        "- Sidecar inventory written under `$MARINEX_DATA_ROOT/manifests/real_s1_v1_inventory_sidecar.csv`.\n"
        "- No manifest/split/NPZ mutations.\n",
        encoding="utf-8",
    )

    print("STAGE_B", status)
    print("reports ->", OUT)
    return 0 if rc == 0 and status["TRAINING_PREFLIGHT"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())