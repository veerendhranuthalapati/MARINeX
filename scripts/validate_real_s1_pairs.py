"""
Image/mask pair validation for REAL_S1_V1 (real label semantics).
Writes data/pairs/real_s1/{valid,invalid}_pairs.csv. Never deletes data.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import manifest_build, validate

if __name__ == "__main__":
    rows = manifest_build.build_manifest_rows()
    checkable = [r for r in rows if r.downloaded and r.mask_sha256 is not None]
    results = validate.validate_downloaded(rows)
    counts = validate.write_pair_csv(results, Path("data/pairs/real_s1"))
    print("pairs checked   : %d" % len(results))
    print("valid          : %d" % counts["valid"])
    print("invalid        : %d" % counts["invalid"])
    for r in results:
        if not r.valid:
            print("  INVALID %s : %s" % (r.sample_id, r.reason))
    if not checkable:
        print("(no downloaded pairs yet - run scripts/fetch_real_s1.py)",
              file=sys.stderr)