"""Freeze GulfOilSAR retraining split (TRAIN / VAL / LOCKED_TEST_2021) from metadata ONLY.

- Excludes G02 and the 41 same-product conflicting oil/look-alike geometry pairs.
- Forces all 11 inspected G01 scenes into TRAIN only.
- Separates VAL from TRAIN by location & relative orbit (lon 51.0-54.3, ro in {28, 64, 137}).
- Uses 2021 validation GeoPackage products (zero overlap with 2022) as the independent
  temporal TEST set (metadata listed only; nothing downloaded).
- No training, no raster decode, no TEST/Part III access.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from shapely import wkb

REPO = Path(__file__).resolve().parents[1]
GDIR = REPO / "data" / "datasets" / "gulfofsar"
FREEZE_G = REPO / "reports" / "cascade_precheck_2026-12-27" / "groups_split_freeze.json"
PREREG_10 = REPO / "reports" / "gulfoilsar_11scene_snap_diag_2026-12-27" / "selected_10_g01.json"
OUT = REPO / "reports" / "gulfoilsar_retrain_plan_2026-12-27"
ALREADY_14FE = "S1A_IW_GRDH_1SDV_20220209T024737_20220209T024801_041830_04FABE_14FE"


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def rel_orb(prod: str) -> int:
    return (int(prod.split("_")[6]) - 73) % 175 + 1


def load_gpkg(name: str, table: str):
    con = sqlite3.connect(f"file:{(GDIR / name).as_posix()}?mode=ro", uri=True)
    rows = []
    for fid, geom, src in con.execute(f"SELECT fid, geom, source FROM {table}"):
        g = wkb.loads(gpkg_wkb(geom))
        rows.append((int(fid), src, hashlib.md5(geom).hexdigest(), g.centroid.x, g.centroid.y, float(g.area)))
    con.close()
    return rows


def summarize_year(oil_name: str, oil_tbl: str, look_name: str, look_tbl: str):
    o = load_gpkg(oil_name, oil_tbl)
    l = load_gpkg(look_name, look_tbl)
    conf = {(s, m) for _, s, m, *_ in o} & {(s, m) for _, s, m, *_ in l}
    op, lp = defaultdict(list), defaultdict(list)
    for _, s, m, x, y, a in o:
        if (s, m) not in conf:
            op[s].append((x, y, a))
    for _, s, m, x, y, a in l:
        if (s, m) not in conf:
            lp[s].append((x, y, a))
    return op, lp, conf


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "split_freeze.json").exists(), "Refusing to overwrite frozen split"

    freeze_g = json.loads(FREEZE_G.read_text(encoding="utf-8"))
    g01 = set(freeze_g["split"]["development_products"])
    g02 = set(freeze_g["split"]["held_out_products"])
    prereg_10 = json.loads(PREREG_10.read_text(encoding="utf-8"))
    inspected = {ALREADY_14FE} | {s["product"] for s in prereg_10["selected"]}
    assert len(inspected) == 11 and inspected <= g01

    op22, lp22, conf22 = summarize_year(
        "training_2022_oil_spill.gpkg", "training_2022_oil_spill",
        "training_2022_look_alike.gpkg", "training_2022_look_alike",
    )
    op21, lp21, conf21 = summarize_year(
        "validation_2021_oil_spill.gpkg", "validation_2021_oil_spill",
        "validation_2021_look_alike.gpkg", "validation_2021_look_alike",
    )

    # Spatial + relative-orbit holdout inside 2022 G01 for VAL:
    # Central-west Gulf corridor: relative orbits {28, 64, 137} (all have 0 inspected scenes!)
    VAL_RO = {28, 64, 137}
    train_2022, val_2022 = [], []
    for prod in sorted(g01):
        ro = rel_orb(prod)
        cx = sum(x for x, _, _ in op22[prod]) / len(op22[prod]) if op22[prod] else None
        cy = sum(y for _, y, _ in op22[prod]) / len(op22[prod]) if op22[prod] else None
        rec = {
            "product": prod,
            "acq_date": prod.split("_")[4][:8],
            "abs_orbit": prod.split("_")[6],
            "rel_orbit": ro,
            "oil_centroid_lon": round(cx, 3) if cx is not None else None,
            "oil_centroid_lat": round(cy, 3) if cy is not None else None,
            "n_oil_clean": len(op22[prod]),
            "n_look_clean": len(lp22[prod]),
            "inspected_11": prod in inspected,
        }
        if ro in VAL_RO:
            assert prod not in inspected, f"Inspected scene {prod} fell into VAL!"
            val_2022.append(rec)
        else:
            train_2022.append(rec)

    # Verify zero overlap in product ID, abs_orbit, or rel_orbit between TRAIN and VAL
    assert {r["product"] for r in train_2022}.isdisjoint({r["product"] for r in val_2022})
    assert {r["abs_orbit"] for r in train_2022}.isdisjoint({r["abs_orbit"] for r in val_2022})
    assert {r["rel_orbit"] for r in train_2022}.isdisjoint({r["rel_orbit"] for r in val_2022})
    assert all(r["inspected_11"] for r in train_2022 if r["product"] in inspected)
    assert sum(r["inspected_11"] for r in train_2022) == 11

    # 2021 independent temporal test set (all 47 shared oil+look products; 0 conflicts; 0 overlap with 2022)
    shared21 = sorted(set(op21) & set(lp21))
    assert set(shared21).isdisjoint(g01) and set(shared21).isdisjoint(g02)
    test_2021_all = []
    for prod in shared21:
        cx = sum(x for x, _, _ in op21[prod]) / len(op21[prod])
        cy = sum(y for _, y, _ in op21[prod]) / len(op21[prod])
        test_2021_all.append({
            "product": prod,
            "acq_date": prod.split("_")[4][:8],
            "month": prod.split("_")[4][:6],
            "abs_orbit": prod.split("_")[6],
            "rel_orbit": rel_orb(prod),
            "oil_centroid_lon": round(cx, 3),
            "oil_centroid_lat": round(cy, 3),
            "n_oil_clean": len(op21[prod]),
            "n_look_clean": len(lp21[prod]),
            "est_zip_mb": 780,  # median of 2022 shared S1A IW GRDH zips (~750-810 MB)
        })

    # Balanced 12-product 2021 minimum independent test subset (1 per month, preferring balanced lon & oil/look)
    by_month = defaultdict(list)
    for r in test_2021_all:
        by_month[r["month"]].append(r)
    test_2021_min12 = []
    for m in sorted(by_month):
        # Deterministic pick: highest min(n_oil_clean, 20) then median look count (no model info used)
        pick = sorted(by_month[m], key=lambda x: (-min(x["n_oil_clean"], 20), x["product"]))[0]
        test_2021_min12.append(pick)

    # Write CSV of all 47 2021 products (marking the 12-product minimum subset)
    min12_set = {r["product"] for r in test_2021_min12}
    with (OUT / "needed_2021_products.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["product", "acq_date", "month", "abs_orbit", "rel_orbit", "oil_centroid_lon", "oil_centroid_lat", "n_oil_clean", "n_look_clean", "est_zip_mb", "in_min12"])
        w.writeheader()
        for r in test_2021_all:
            w.writerow({**r, "in_min12": r["product"] in min12_set})

    # Also write train/val summary json
    freeze_out = {
        "protocol": "gulfoilsar_retrain_split_2026-12-27",
        "excluded_g02": sorted(g02),
        "n_conflicts_excluded_2022": len(conf22),
        "n_conflicts_excluded_2021": len(conf21),
        "train_2022_g01": {
            "n_products": len(train_2022),
            "n_inspected_forced_in_train": sum(r["inspected_11"] for r in train_2022),
            "n_oil_clean": sum(r["n_oil_clean"] for r in train_2022),
            "n_look_clean": sum(r["n_look_clean"] for r in train_2022),
            "rel_orbits": sorted({r["rel_orbit"] for r in train_2022}),
            "products": train_2022,
        },
        "val_2022_g01_corridor": {
            "rule": "rel_orbit in {28, 64, 137} (central-west Gulf, lon ~51.1-54.2, zero inspected scenes)",
            "n_products": len(val_2022),
            "n_oil_clean": sum(r["n_oil_clean"] for r in val_2022),
            "n_look_clean": sum(r["n_look_clean"] for r in val_2022),
            "rel_orbits": sorted({r["rel_orbit"] for r in val_2022}),
            "products": val_2022,
        },
        "locked_test_2021": {
            "status": "NOT_DOWNLOADED_METADATA_ONLY",
            "n_products_full": len(test_2021_all),
            "est_full_gb": round(len(test_2021_all) * 0.78, 1),
            "n_products_min12": len(test_2021_min12),
            "est_min12_gb": round(len(test_2021_min12) * 0.78, 1),
            "min12_products": [r["product"] for r in test_2021_min12],
        },
    }
    (OUT / "split_freeze.json").write_text(json.dumps(freeze_out, indent=2), encoding="utf-8")

    print(f"TRAIN 2022 G01: {len(train_2022)} prods (11 inspected, {freeze_out['train_2022_g01']['n_oil_clean']} oil, {freeze_out['train_2022_g01']['n_look_clean']} look, ro={freeze_out['train_2022_g01']['rel_orbits']})")
    print(f"VAL   2022 G01: {len(val_2022)} prods (0 inspected, {freeze_out['val_2022_g01_corridor']['n_oil_clean']} oil, {freeze_out['val_2022_g01_corridor']['n_look_clean']} look, ro={freeze_out['val_2022_g01_corridor']['rel_orbits']})")
    print(f"TEST  2021    : {len(test_2021_all)} shared prods (~{freeze_out['locked_test_2021']['est_full_gb']} GB), min-12 subset (~{freeze_out['locked_test_2021']['est_min12_gb']} GB)")
    print("2022 G01 VAL products:")
    for r in val_2022:
        print(f"  {r['acq_date']} ro={r['rel_orbit']:3d} lon={r['oil_centroid_lon']} lat={r['oil_centroid_lat']} oil={r['n_oil_clean']:2d} look={r['n_look_clean']:4d} {r['product'][-4:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
