"""Opt-in R1 sampling tables. No raster or GPU reads in this module."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_zero_blobs(path, split_map):
    """Reject non-TRAIN rows before inspecting their features or coordinates."""
    used, counts = [], Counter()
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            counts["total"] += 1
            if row.get("split") != "TRAIN" or split_map.get(row["sample_id"]) != "TRAIN":
                counts["rejected_non_train"] += 1
                continue
            if row.get("class") != "oil" or float(row["oil_overlap_frac"]) != 0:
                counts["rejected_not_zero_overlap_oil"] += 1
                continue
            assert split_map[row["sample_id"]] == row["split"] == "TRAIN"
            used.append(row)
    counts["used"] = len(used)
    counts["val_used"] = 0
    return used, dict(counts)


def add_sampling_flags(parser):
    parser.add_argument("--hardneg-blobs", default="", help="TRAIN oil zero-overlap blob CSV")
    parser.add_argument("--hardneg-weight", type=float, default=1.0)
    parser.add_argument("--lookalike-weight", type=float, default=1.0)
    parser.add_argument("--sampling-tables", default="", help="Measured TRAIN crop tables for R1")


def load_tables(path, blob_csv, split_map, hardneg_weight=1., lookalike_weight=1.):
    if hardneg_weight < 1 or lookalike_weight < 1 or not np.isfinite(hardneg_weight + lookalike_weight):
        raise ValueError("sampling weights must be finite and >=1")
    blobs, counts = train_zero_blobs(blob_csv, split_map)
    print("R1 blob rows: " + json.dumps(counts, sort_keys=True), flush=True)
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    if table.get("blob_csv_sha256") != sha256(blob_csv) or not table.get("complete"):
        raise ValueError("missing/incomplete or mismatched measured sampling tables")
    scenes = table["scenes"]
    for sid, scene in scenes.items():
        assert split_map.get(sid) == scene["split"] == "TRAIN", "non-TRAIN sampling table"
        assert scene.get("source_record") != "13761290", "Part III forbidden"
    if not {b["sample_id"] for b in blobs} <= scenes.keys():
        raise ValueError("TRAIN blob scenes missing from measured tables")
    extra = {}
    for sid, scene in scenes.items():
        u = scene["uniform"]
        weights = np.asarray([hardneg_weight if t[3] else 1. for t in u])
        if scene["dark_top_half"]:
            weights *= lookalike_weight
        extra[sid] = float(weights.mean() - 1.)
    # Cap each scene at 20% of total EXTRA mass, preserving baseline mass.
    active = [x for x in extra.values() if x > 0]
    if active and len(active) < 5:
        raise ValueError("20% extra-mass cap needs at least five eligible scenes")
    for _ in range(1000):
        cap = sum(extra.values()) * .2
        if all(v <= cap + 1e-10 for v in extra.values()):
            break
        extra = {s: min(v, cap) for s, v in extra.items()}
    table["scene_weights"] = {s: 1. + v for s, v in extra.items()}
    table["hardneg_weight"] = float(hardneg_weight)
    table["lookalike_weight"] = float(lookalike_weight)
    table["blob_counts"] = counts
    table["max_scene_extra_mass_share"] = max(extra.values(), default=0.) / max(sum(extra.values()), 1e-12)
    return table


def choose_crop(rng, *, positive, hard_negative, uniform, positive_fraction,
                hard_negative_fraction, height, width, tile, hardneg_weight=1., weighted=False):
    """Shared decision path, including identical RNG consumption for legacy draws.

    Table entries are [y, x, positive_pixels, contains_zero_overlap_blob].
    The opt-in weighted uniform branch draws from measured nonoverlapping tiles.
    """
    if positive_fraction > 0 and positive and rng.rand() < positive_fraction:
        candidates, draw = positive, "positive_window"
    elif hard_negative and rng.rand() < hard_negative_fraction:
        candidates, draw = hard_negative, "hard_negative"
    elif weighted:
        candidates, draw = uniform, "uniform"
    else:
        return [int(rng.randint(0, max(1, height-tile+1))),
                int(rng.randint(0, max(1, width-tile+1))), None, None], "uniform"
    if weighted:
        w = np.asarray([hardneg_weight if c[3] else 1. for c in candidates], dtype=float)
        pick = int(rng.choice(len(candidates), p=w/w.sum()))
    else:
        pick = int(rng.randint(len(candidates)))
    return candidates[pick], draw


class SceneSampler:
    def __init__(self, dataset, table, seed):
        self.dataset, self.table, self.seed = dataset, table, seed

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        w = np.asarray([self.table["scene_weights"][i["sample_id"]] for i in self.dataset.items])
        rng = np.random.RandomState(self.seed + 2_000_003 + self.dataset._epoch * 10_007)
        yield from rng.choice(len(w), size=len(self), replace=True, p=w/w.sum()).tolist()
