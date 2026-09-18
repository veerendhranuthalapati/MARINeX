"""Build the REAL_S1_V1 manifest (data/manifests/REAL_S1_V1.csv)."""

from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import manifest_build

if __name__ == "__main__":
    out = Path("data/manifests/REAL_S1_V1.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = manifest_build.build_manifest_rows(out)
    print(f"REAL_S1_V1 manifest rows: {len(rows)}")
    print("class:copy  status:count")
    for (k, v) in Counter((r.klass, r.validation_status) for r in rows).most_common():
        print(f"  {k[0]:10s} {k[1]:28s} {v}")
    print(f"downloaded: {sum(1 for r in rows if r.downloaded)}")
    print(f"saved -> {out}")