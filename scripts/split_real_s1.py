"""
Group-aware scene split for REAL_S1_V1 (Part III LOCKED).
Writes data/splits/real_s1_v1_split.json and re-embeds the dataset_split column
in the manifest CSV. Hard-fails on any leakage.
"""

from __future__ import annotations
import csv as _csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import manifest_build, scene

SPLIT_CSV = Path("data/manifests/REAL_S1_V1.csv")
SPLIT_JSON = Path("data/splits/real_s1_v1_split.json")

if __name__ == "__main__":
    rows = manifest_build.build_manifest_rows()
    split = scene.group_aware_split(rows, train_ratio=0.70, val_ratio=0.15,
                                    test_ratio=0.15, seed=42)
    scene.assert_no_leakage(split)
    scene.save_split(split, SPLIT_JSON)

    # persist the assigned split back into every manifest row (UPPERCASE)
    assign = {}
    for split_name, sample_ids in split["splits"].items():
        for sid in sample_ids:
            assign[sid] = split_name.upper()
    for r in rows:
        r.dataset_split = assign.get(r.sample_id, r.dataset_split)

    with open(SPLIT_CSV, "r", encoding="utf-8", newline="") as fh:
        reader = list(_csv.DictReader(fh))
    if not reader:
        raise SystemExit("manifest CSV empty")
    by_id = {r.sample_id: r.dataset_split for r in rows}
    for row in reader:
        if row["sample_id"] in by_id:
            row["dataset_split"] = by_id[row["sample_id"]]
    with open(SPLIT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(reader[0].keys()))
        w.writeheader()
        w.writerows(reader)

    print("split saved -> %s" % SPLIT_JSON)
    for k, v in split["sample_counts"].items():
        print("  %-12s %d samples | classes %s" % (k, v["n"], v["classes"]))
    print("leakage check: PASS (zero overlap, locked test isolated)")