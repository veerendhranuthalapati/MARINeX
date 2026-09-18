"""
Conservative scene grouping + group-aware split for the REAL S1 dataset.

Constraints from the phase rules:
  * We must NOT do a naive random image/patch split if multiple patches share a
    parent Sentinel-1 scene.
  * The Zenodo archive provides 2048x2048x2 image products with NO acquisition
    scene IDs. We therefore treat each 2048x2048 image as the atomic grouping
    unit (parent_scene_id == the image product). Any future tiling into 256px
    patches keeps all patches of an image inside one split. This is honest:
    we do NOT claim to recover true acquisition-scene identity.
  * Part III (10.5281/zenodo.13761290) is a LOCKED test archive. Every Part III
    member is assigned split=LOCKED_TEST and never enters train/val.
  * The split is deterministic (fixed seed, sorted group keys) and reported in
    the same group-aware JSON shape used by the synthetic baseline so existing
    leakage checks can be reused verbatim.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from .manifest_build import ManifestRow


def assign_parent_scene(rows: List[ManifestRow]) -> None:
    """parent_scene_id is the image product (see module docstring)."""
    for r in rows:
        r.parent_scene_id = "parent:" + r.sample_id


def group_aware_split(rows: List[ManifestRow], train_ratio: float = 0.70,
                      val_ratio: float = 0.15, test_ratio: float = 0.15,
                      seed: int = 42) -> Dict[str, Any]:
    """Group-aware split at parent_scene_id level; Part III always locked."""
    assign_parent_scene(rows)

    usable = [r for r in rows if r.source_record != "13761290"]
    locked = [r for r in rows if r.source_record == "13761290"]

    groups: Dict[str, List[ManifestRow]] = {}
    for r in usable:
        groups.setdefault(r.parent_scene_id, []).append(r)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    n = len(keys)
    n_val = max(1, int(round(n * val_ratio)))
    n_test = max(1, int(round(n * test_ratio)))
    n_train = max(0, n - n_val - n_test)
    if n_train < 1:
        raise ValueError("not enough groups to form non-empty train split")

    train_keys, val_keys, test_keys = keys[:n_train], keys[n_train:n_train + n_val], keys[n_train + n_val:]

    train_rows = [r for k in train_keys for r in groups[k]]
    val_rows = [r for k in val_keys for r in groups[k]]
    test_rows = [r for k in test_keys for r in groups[k]]

    for r in train_rows:
        r.dataset_split = "TRAIN"
    for r in val_rows:
        r.dataset_split = "VAL"
    for r in test_rows:
        r.dataset_split = "TEST"
    for r in locked:
        r.dataset_split = "LOCKED_TEST"

    def counts(rs: List[ManifestRow]) -> Dict[str, Any]:
        c = Counter(r.klass for r in rs)
        return {"n": len(rs), "classes": dict(c)}

    return {
        "split_strategy": "group_aware_parent_scene",
        "grouping_policy": (
            "each 2048x2048 image product is the atomic grouping unit; "
            "true acquisition scene identity is not provided by the dataset"),
        "random_seed": seed,
        "part_iii_policy": "LOCKED_TEST (10.5281/zenodo.13761290) never used for fitting/tuning",
        "parent_scenes": {
            "train": train_keys, "val": val_keys, "test": test_keys,
            "locked_test": [r.parent_scene_id for r in locked],
        },
        "sample_counts": {
            "train": counts(train_rows), "val": counts(val_rows),
            "test": counts(test_rows), "locked_test": counts(locked),
        },
        "splits": {
            "train": [r.sample_id for r in train_rows],
            "val": [r.sample_id for r in val_rows],
            "test": [r.sample_id for r in test_rows],
            "locked_test": [r.sample_id for r in locked],
        },
    }


def assert_no_leakage(split: Dict[str, Any]) -> bool:
    """Fail hard if any group or sample appears in more than one split."""
    sc = {k: set(split["parent_scenes"][k]) for k in ("train", "val", "test")}
    sm = {k: set(split["splits"][k]) for k in ("train", "val", "test")}
    keys = ("train", "val", "test")
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = keys[i], keys[j]
            if sc[a] & sc[b] or sm[a] & sm[b]:
                raise AssertionError("leakage between %s and %s" % (a, b))
    overlap_locked = (sc["train"] | sc["val"] | sc["test"]) & set(split["parent_scenes"]["locked_test"])
    if overlap_locked:
        raise AssertionError("locked test mixed into train/val/test")
    return True


def save_split(split: Dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return out_path