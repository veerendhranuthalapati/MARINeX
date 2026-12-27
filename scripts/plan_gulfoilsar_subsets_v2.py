"""Deterministic TRAIN/VAL subset box planner for GulfOilSAR retraining v2.

Keeps the frozen split_freeze.json product assignment UNCHANGED.
Enforces a strict 10 km (0.10 deg) buffer between every TRAIN subset box and
every VAL subset box. Keeps confirmed_oil, confirmed_lookalike (look-alike-only),
and unlabeled_water strictly separated.
No raster decoding, no SNAP, no training, no downloads, no G02/TEST/Part III.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from shapely import wkb
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
GDIR = REPO / "data" / "datasets" / "gulfofsar"
OUT = REPO / "reports" / "gulfoilsar_retrain_plan_2026-12-27"
SF = json.loads((OUT / "split_freeze.json").read_text(encoding="utf-8"))

HALF = 0.105        # 0.21 x 0.21 deg -> ~2338 x 2338 px @ 8.983e-5 deg/px
BUFFER_DEG = 0.10   # ~10-11 km spatial buffer between any TRAIN and VAL subset box


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def box_distance_km(b1, b2) -> float:
    if b1.intersects(b2):
        return 0.0
    # Compute closest points along bbox edges in lon/lat then haversine
    x1 = max(b1.bounds[0], min(b2.bounds[0], b1.bounds[2]))
    y1 = max(b1.bounds[1], min(b2.bounds[1], b1.bounds[3]))
    x2 = max(b2.bounds[0], min(b1.bounds[0], b2.bounds[2]))
    y2 = max(b2.bounds[1], min(b1.bounds[1], b2.bounds[3]))
    R = 6371.0
    p1, p2 = math.radians(y1), math.radians(y2)
    dp = math.radians(y2 - y1)
    dl = math.radians(x2 - x1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R * math.asin(math.sqrt(a))


def make_box(cx: float, cy: float):
    w, s, e, n = round(cx - HALF, 4), round(cy - HALF, 4), round(cx + HALF, 4), round(cy + HALF, 4)
    return box(w, s, e, n), [w, s, e, n], f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"


def load_layer(name: str, tbl: str, keep: set[str]):
    con = sqlite3.connect(f"file:{(GDIR / name).as_posix()}?mode=ro", uri=True)
    rows = []
    for fid, geom, src in con.execute(f"SELECT fid, geom, source FROM {tbl}"):
        if src not in keep:
            continue
        g = wkb.loads(gpkg_wkb(geom))
        rows.append((int(fid), src, hashlib.md5(geom).hexdigest(), g))
    con.close()
    return rows


def main() -> int:
    train_prods = sorted(r["product"] for r in SF["train_2022_g01"]["products"])
    val_prods = sorted(r["product"] for r in SF["val_2022_g01_corridor"]["products"])
    all_keep = set(train_prods) | set(val_prods)

    oil = load_layer("training_2022_oil_spill.gpkg", "training_2022_oil_spill", all_keep)
    look = load_layer("training_2022_look_alike.gpkg", "training_2022_look_alike", all_keep)
    conf = {(s, m) for _, s, m, _ in oil} & {(s, m) for _, s, m, _ in look}

    oil_by = defaultdict(list)
    look_by = defaultdict(list)
    for fid, s, m, g in oil:
        if (s, m) not in conf:
            oil_by[s].append((fid, g))
    for fid, s, m, g in look:
        if (s, m) not in conf:
            look_by[s].append((fid, g))

    def build_product_subsets(prod: str, split: str, forbidden_boxes: list):
        o_list = oil_by[prod]
        l_list = look_by[prod]
        o_geoms = [g for _, g in o_list]
        l_geoms = [g for _, g in l_list]

        def clears_forbidden(b) -> bool:
            return all(b.distance(fb) >= BUFFER_DEG for fb in forbidden_boxes)

        picked = []

        # 1. confirmed_oil subset (largest clean oil polygon clearing buffer)
        oil_sorted = sorted(o_list, key=lambda x: -x[1].area)
        for fid, g in oil_sorted:
            b, bbox, wkt = make_box(g.centroid.x, g.centroid.y)
            if clears_forbidden(b):
                n_o = sum(1 for og in o_geoms if og.intersects(b))
                n_l = sum(1 for lg in l_geoms if lg.intersects(b))
                picked.append({
                    "split": split, "product": prod, "subset_type": "confirmed_oil",
                    "anchor_fid": fid, "bbox": bbox, "wkt": wkt, "n_oil_in_box": n_o, "n_look_in_box": n_l,
                    "box_obj": b,
                })
                break

        # 2. confirmed_lookalike subset (must contain >=1 look-alike and 0 oil polygons)
        look_sorted = sorted(l_list, key=lambda x: -x[1].area)
        for fid, g in look_sorted[:150]:
            b, bbox, wkt = make_box(g.centroid.x, g.centroid.y)
            if not clears_forbidden(b):
                continue
            if any(og.intersects(b) for og in o_geoms):
                continue
            n_l = sum(1 for lg in l_geoms if lg.intersects(b))
            picked.append({
                "split": split, "product": prod, "subset_type": "confirmed_lookalike",
                "anchor_fid": fid, "bbox": bbox, "wkt": wkt, "n_oil_in_box": 0, "n_look_in_box": n_l,
                "box_obj": b,
            })
            break

        # 3. unlabeled_water subset (0 oil and 0 look-alike polygons inside box)
        if o_geoms:
            ref_x = sum(g.centroid.x for g in o_geoms) / len(o_geoms)
            ref_y = sum(g.centroid.y for g in o_geoms) / len(o_geoms)
            offsets = [(dx, dy) for dx in (-0.35, 0.0, 0.35) for dy in (-0.35, 0.0, 0.35) if (dx, dy) != (0, 0)]
            for dx, dy in offsets:
                b, bbox, wkt = make_box(ref_x + dx, ref_y + dy)
                if not clears_forbidden(b):
                    continue
                if any(og.intersects(b) for og in o_geoms) or any(lg.intersects(b) for lg in l_geoms):
                    continue
                picked.append({
                    "split": split, "product": prod, "subset_type": "unlabeled_water",
                    "anchor_fid": None, "bbox": bbox, "wkt": wkt, "n_oil_in_box": 0, "n_look_in_box": 0,
                    "box_obj": b,
                })
                break

        return picked

    # Place VAL subsets first (frozen VAL split takes priority so VAL has full coverage)
    val_subsets = []
    for p in val_prods:
        val_subsets.extend(build_product_subsets(p, "VAL", []))
    val_boxes = [s["box_obj"] for s in val_subsets]

    # Place TRAIN subsets respecting 10 km (0.10 deg) buffer from every VAL subset box
    train_subsets = []
    train_dropped_by_buffer = []
    for p in train_prods:
        got = build_product_subsets(p, "TRAIN", val_boxes)
        got_types = {s["subset_type"] for s in got}
        for need in ("confirmed_oil", "confirmed_lookalike", "unlabeled_water"):
            if need not in got_types:
                train_dropped_by_buffer.append((p, need))
        train_subsets.extend(got)

    # Measure exact min distance and overlap count across ALL TRAIN vs VAL subset pairs
    min_dist_km = float("inf")
    min_pair = None
    overlap_count = 0
    for ts in train_subsets:
        for vs in val_subsets:
            d = box_distance_km(ts["box_obj"], vs["box_obj"])
            if ts["box_obj"].intersects(vs["box_obj"]):
                overlap_count += 1
            if d < min_dist_km:
                min_dist_km = d
                min_pair = (ts["product"][-4:], ts["subset_type"], vs["product"][-4:], vs["subset_type"])

    assert overlap_count == 0, f"Found {overlap_count} overlapping TRAIN/VAL boxes!"

    def strip(s):
        return {k: v for k, v in s.items() if k != "box_obj"}

    from collections import Counter
    v_counts = Counter(s["subset_type"] for s in val_subsets)
    t_counts = Counter(s["subset_type"] for s in train_subsets)
    result = {
        "protocol": "gulfoilsar_retrain_split_2026-12-27_v2",
        "half_deg": HALF,
        "buffer_deg": BUFFER_DEG,
        "overlap_count_train_val": overlap_count,
        "min_distance_km_train_val": round(min_dist_km, 2),
        "closest_pair": list(min_pair),
        "val_subset_counts": dict(v_counts),
        "train_subset_counts": dict(t_counts),
        "train_missing_or_buffered_out": len(train_dropped_by_buffer),
        "val_subsets": [strip(s) for s in val_subsets],
        "train_subsets": [strip(s) for s in train_subsets],
    }
    (OUT / "subsets_plan_v2.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"VAL   subsets: {dict(v_counts)} (total={len(val_subsets)})")
    print(f"TRAIN subsets: {dict(t_counts)} (total={len(train_subsets)}, dropped/unavailable={len(train_dropped_by_buffer)})")
    print(f"TRAIN-VAL overlaps: {overlap_count}, min_distance_km: {min_dist_km:.2f} km (closest={min_pair})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
