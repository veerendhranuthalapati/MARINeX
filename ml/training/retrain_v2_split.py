"""Split guards for REAL_S1 retrain campaign v2 (TRAIN/VAL only)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

FORBIDDEN = frozenset({"TEST", "LOCKED_TEST"})


def assert_split_rows(rows: Sequence, split_map: Dict[str, str], context: str = "") -> Dict[str, int]:
    """Hard-fail if any row is not TRAIN or VAL."""
    counts = {"TRAIN": 0, "VAL": 0, "other": 0, "forbidden": 0}
    bad = []
    for r in rows:
        sp = split_map.get(r.sample_id)
        if sp in FORBIDDEN:
            counts["forbidden"] += 1
            bad.append((r.sample_id, sp))
        elif sp in ("TRAIN", "VAL"):
            counts[sp] += 1
        else:
            counts["other"] += 1
            bad.append((r.sample_id, sp))
    if bad:
        raise AssertionError(
            "%s: %d samples outside TRAIN/VAL (first=%s)"
            % (context or "split_assert", len(bad), bad[:5])
        )
    return counts


def filter_train_val(rows: Sequence, split_map: Dict[str, str]) -> List:
    out = []
    for r in rows:
        sp = split_map.get(r.sample_id)
        if sp in ("TRAIN", "VAL"):
            out.append(r)
    return out