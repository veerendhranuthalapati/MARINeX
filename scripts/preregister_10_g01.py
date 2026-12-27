"""Pre-register 10 G01 GulfOilSAR products from metadata ONLY (no model scoring, no raster decode).

Excludes G02 and 14FE. Excludes same-product conflicting oil/look-alike geometry pairs.
Selects 10 products evenly spaced by acquisition date.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

from shapely import wkb

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "gulfoilsar_11scene_snap_diag_2026-12-27"
GPKG_DIR = REPO / "data" / "datasets" / "gulfofsar"
FREEZE = REPO / "reports" / "cascade_precheck_2026-12-27" / "groups_split_freeze.json"
SAFE_DIR = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "scenes" / "gulfoilsar_2022_shared"
ALREADY_DONE = "S1A_IW_GRDH_1SDV_20220209T024737_20220209T024801_041830_04FABE_14FE"
G02_FORBIDDEN = "S1A_IW_GRDH_1SDV_20220930T135205_20220930T135234_045235_05682E_94EF"


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def load_rows(gpkg: Path, table: str) -> list[dict]:
    con = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro", uri=True)
    out = []
    for fid, geom, source in con.execute(f"SELECT fid, geom, source FROM {table}"):
        parsed = wkb.loads(gpkg_wkb(geom))
        out.append({
            "fid": int(fid),
            "source": source,
            "geom_md5": hashlib.md5(geom).hexdigest(),
            "bounds": list(parsed.bounds),
            "area_deg2": float(parsed.area),
        })
    con.close()
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    out_json = OUT / "selected_10_g01.json"
    out_md = OUT / "PRE_REGISTRATION.md"
    assert not out_json.exists(), "Refusing to overwrite existing pre-registration"

    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    g01 = set(freeze["split"]["development_products"])
    g02 = set(freeze["split"]["held_out_products"])
    assert G02_FORBIDDEN in g02 and ALREADY_DONE in g01

    oil = load_rows(GPKG_DIR / "training_2022_oil_spill.gpkg", "training_2022_oil_spill")
    look = load_rows(GPKG_DIR / "training_2022_look_alike.gpkg", "training_2022_look_alike")
    oil_keys = {(r["source"], r["geom_md5"]) for r in oil}
    look_keys = {(r["source"], r["geom_md5"]) for r in look}
    conflicts = oil_keys & look_keys
    print(f"Total same-product conflicting pairs excluded: {len(conflicts)}")

    oil_by = {}
    look_by = {}
    for r in oil:
        if (r["source"], r["geom_md5"]) in conflicts:
            continue
        oil_by.setdefault(r["source"], []).append(r)
    for r in look:
        if (r["source"], r["geom_md5"]) in conflicts:
            continue
        look_by.setdefault(r["source"], []).append(r)

    candidates = []
    for prod in sorted(g01):
        if prod in g02 or prod == ALREADY_DONE:
            continue
        zpath = SAFE_DIR / f"{prod}.zip"
        if not zpath.is_file():
            continue
        o_list = oil_by.get(prod, [])
        if not o_list:
            continue
        l_list = look_by.get(prod, [])
        # Extract acquisition date YYYYMMDDTHHMMSS
        acq = prod.split("_")[4]
        # Largest non-conflicting oil polygon bounds as anchor for subset centering
        largest = max(o_list, key=lambda x: x["area_deg2"])
        cx = 0.5 * (largest["bounds"][0] + largest["bounds"][2])
        cy = 0.5 * (largest["bounds"][1] + largest["bounds"][3])
        # Build 0.26 deg x 0.26 deg geoRegion centered on largest oil polygon (2894 x 2894 px @ 8.983e-5 deg)
        half = 0.13
        w, s, e, n = round(cx - half, 4), round(cy - half, 4), round(cx + half, 4), round(cy + half, 4)
        wkt = f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"
        candidates.append({
            "product": prod,
            "acq_time": acq,
            "zip_mb": round(zpath.stat().st_size / (1024 * 1024), 1),
            "n_oil_clean": len(o_list),
            "n_lookalike_clean": len(l_list),
            "anchor_oil_fid": largest["fid"],
            "anchor_oil_area_deg2": largest["area_deg2"],
            "subset_bbox_lonlat": [w, s, e, n],
            "subset_wkt": wkt,
        })

    # Evenly spread 10 products across the sorted acquisition-date list
    candidates.sort(key=lambda r: (r["acq_time"], r["product"]))
    n_cand = len(candidates)
    indices = [int(round(i * (n_cand - 1) / 9)) for i in range(10)]
    assert len(set(indices)) == 10
    selected = [candidates[i] for i in indices]

    payload = {
        "rule": "10 G01 products evenly spaced by acquisition date from metadata only; excludes G02, 14FE, and same-product conflicting oil/look-alike geometry pairs. No swaps after seeing results.",
        "n_g01_eligible": n_cand,
        "n_conflicts_excluded": len(conflicts),
        "selected_indices": indices,
        "selected": selected,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Pre-registration: 10 Additional G01 GulfOilSAR Products (`2026-12-27`)",
        "",
        "Written **before** running SNAP or any model on these 10 products. **No swaps allowed after seeing results.**",
        "",
        f"- Eligible `G01` products with ≥1 clean oil polygon (excluding `G02`, `14FE`, and `{len(conflicts)}` same-product conflicting pairs): **`{n_cand}`**.",
        "- Selection rule: 10 evenly spaced indices after sorting chronologically by acquisition timestamp (`indices = " + str(indices) + "`).",
        "- Subset rule: `0.26° × 0.26°` (`~2894×2894 px` at `8.983e-5 deg/px`) centered on the largest clean oil polygon in each product.",
        "- Pipeline: identical SNAP graph (`Apply-Orbit-File → ThermalNoiseRemoval → Remove-GRD-Border-Noise → Calibration(Sigma0) → Subset → Refined Lee 3x3 → Terrain-Correction(10 m, EPSG:4326) → LinearToFromdB`).",
        "- Models/thresholds: frozen `S1_SOFT_GATE` (`threshold=0.50`, no tuning), reporting `p_oil` per block plus **S1 alone** and **soft gate** side by side.",
        "",
        "| # | Product | Acq UTC | ZIP MB | Clean Oil | Clean Look-alike | Anchor Oil fid | Subset BBox (W, S, E, N) |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for i, s in enumerate(selected, 1):
        lines.append(
            f"| {i} | `{s['product']}` | `{s['acq_time']}` | {s['zip_mb']} | {s['n_oil_clean']} | {s['n_lookalike_clean']} | {s['anchor_oil_fid']} | `{s['subset_bbox_lonlat']}` |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    for i, s in enumerate(selected, 1):
        print(f"  {i:2d}. {s['acq_time']}  oil={s['n_oil_clean']:2d}  look={s['n_lookalike_clean']:4d}  {s['product']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
