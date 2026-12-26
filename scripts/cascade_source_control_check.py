"""GulfOilSAR source-controlled classifier check. CPU only. No training.

Reads GulfOilSAR 2022 GeoPackages and shared SAFE zips. Does not open REAL_S1
TEST caches or Zenodo Part III.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tifffile
import torch
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from shapely import wkb
from shapely.geometry import box
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.cascade.classifier import build_classifier, prepare_classifier_input

OUT = ROOT / "reports" / "cascade_precheck_2026-12-27"
GPKG_DIR = ROOT / "data" / "datasets" / "gulfofsar"
SHARED_CSV = ROOT / "reports" / "gulfoilsar_2026-12-26" / "shared_2022_products.csv"
SAFE_DIR = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "scenes" / "gulfoilsar_2022_shared"
CKPT = ROOT / "experiments" / "runs_new" / "cascade_2026-12-26" / "classifier_vh_vv" / "checkpoint_best.pt"
WINDOW = 2048
SEED = 42
N_BOOT = 2000
FORBIDDEN = ("13761290", "part iii", "partiii", "locked_test")


def log(path: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def refuse(path: Path) -> None:
    text = str(path).lower()
    if any(tok in text for tok in FORBIDDEN):
        raise RuntimeError(f"refusing forbidden path {path}")


def gpkg_wkb(blob: bytes) -> bytes:
    flags = blob[3]
    envelope = (flags >> 1) & 7
    sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    return blob[8 + sizes[envelope] :]


def load_layer(path: Path, table: str) -> list[dict]:
    refuse(path)
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    rows = []
    for fid, geom, source in con.execute(f"select fid, geom, source from {table}"):
        parsed = wkb.loads(gpkg_wkb(geom))
        rows.append(
            {
                "fid": int(fid),
                "source": source,
                "geom_md5": hashlib.md5(geom).hexdigest(),
                "geom": parsed,
                "centroid": parsed.centroid,
            }
        )
    con.close()
    return rows


def orbit_id(product: str) -> str:
    return product.split("_")[6]


def geo_block(centroid) -> tuple[int, int]:
    return (int(np.floor(centroid.x)), int(np.floor(centroid.y)))


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def parse_annotation(zf: zipfile.ZipFile) -> dict:
    ann = [n for n in zf.namelist() if "/annotation/s1" in n and n.endswith(".xml") and "-vh-" in n][0]
    root = ET.fromstring(zf.read(ann))
    info = root.find("imageAnnotation").find("imageInformation")
    pts = list(root.find("geolocationGrid").find("geolocationGridPointList"))
    lon = np.array([float(p.find("longitude").text) for p in pts], dtype=np.float64)
    lat = np.array([float(p.find("latitude").text) for p in pts], dtype=np.float64)
    pix = np.array([float(p.find("pixel").text) for p in pts], dtype=np.float64)
    line = np.array([float(p.find("line").text) for p in pts], dtype=np.float64)
    return {
        "n_samples": int(info.find("numberOfSamples").text),
        "n_lines": int(info.find("numberOfLines").text),
        "pix_i": LinearNDInterpolator(np.c_[lon, lat], pix),
        "line_i": LinearNDInterpolator(np.c_[lon, lat], line),
        "lon_i": LinearNDInterpolator(np.c_[pix, line], lon),
        "lat_i": LinearNDInterpolator(np.c_[pix, line], lat),
    }


def parse_calibration(zf: zipfile.ZipFile, pol: str) -> RegularGridInterpolator:
    name = [n for n in zf.namelist() if "calibration/calibration-" in n and f"-{pol}-" in n][0]
    root = ET.fromstring(zf.read(name))
    vectors = list(root.find("calibrationVectorList"))
    lines = np.array([float(v.find("line").text) for v in vectors], dtype=np.float64)
    pixels = np.array([float(x) for x in vectors[0].find("pixel").text.split()], dtype=np.float64)
    sigma = np.array(
        [[float(x) for x in v.find("sigmaNought").text.split()] for v in vectors],
        dtype=np.float64,
    )
    return RegularGridInterpolator((lines, pixels), sigma, bounds_error=False, fill_value=None)


def locate_polygon(geom, meta: dict):
    coords = []
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for poly in polys:
        xs, ys = poly.exterior.coords.xy
        pix = meta["pix_i"](np.asarray(xs), np.asarray(ys))
        line = meta["line_i"](np.asarray(xs), np.asarray(ys))
        if not np.isfinite(pix).all() or not np.isfinite(line).all():
            return None
        coords.append(np.c_[pix, line])
    from shapely.geometry import Polygon, MultiPolygon

    built = [Polygon(c) for c in coords if len(c) >= 4]
    if not built:
        return None
    return built[0] if len(built) == 1 else MultiPolygon(built)


def window_origin(cx: float, cy: float, n_samples: int, n_lines: int) -> tuple[int, int] | None:
    half = WINDOW // 2
    if cx < half or cy < half or cx > n_samples - half or cy > n_lines - half:
        return None
    left = int(round(cx - half))
    top = int(round(cy - half))
    left = min(max(left, 0), n_samples - WINDOW)
    top = min(max(top, 0), n_lines - WINDOW)
    return left, top


def read_tiff(zf: zipfile.ZipFile, pol: str) -> np.ndarray:
    name = [n for n in zf.namelist() if n.endswith(".tiff") and f"-{pol}-" in n][0]
    return tifffile.imread(io.BytesIO(zf.read(name)))


def calibrate_window(dn: np.ndarray, lut: RegularGridInterpolator, top: int, left: int) -> np.ndarray:
    lines = np.arange(top, top + WINDOW, dtype=np.float64)
    pixels = np.arange(left, left + WINDOW, dtype=np.float64)
    grid_l, grid_p = np.meshgrid(lines, pixels, indexing="ij")
    sigma = lut(np.c_[grid_l.ravel(), grid_p.ravel()]).reshape(WINDOW, WINDOW)
    out = np.zeros((WINDOW, WINDOW), dtype=np.float32)
    valid = (dn > 0) & np.isfinite(sigma) & (sigma > 0)
    sigma0 = np.square(dn[valid].astype(np.float64) / sigma[valid])
    db = np.full(dn.shape, np.nan, dtype=np.float64)
    db[valid] = 10.0 * np.log10(np.maximum(sigma0, 1e-12))
    # Match REAL_S1 joint-zero fill: invalid stays 0 dB before clip.
    filled = np.where(np.isfinite(db), db, 0.0)
    return np.clip(filled, -50.0, 10.0).astype(np.float32)


def bootstrap_auc(products: list[str], y: np.ndarray, score: np.ndarray, product_of: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    uniq = np.array(sorted(set(products)))
    point = float(roc_auc_score(y, score))
    stats = []
    for _ in range(N_BOOT):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.isin(product_of, draw)
        # Keep multiplicity by concatenating windows from each drawn product.
        ys = []
        ss = []
        for prod in draw:
            take = product_of == prod
            ys.append(y[take])
            ss.append(score[take])
        yy = np.concatenate(ys)
        sc = np.concatenate(ss)
        if len(np.unique(yy)) < 2:
            continue
        stats.append(float(roc_auc_score(yy, sc)))
    arr = np.asarray(stats, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (float("nan"), float("nan"))
    return {
        "auroc": point,
        "ci95": [float(lo), float(hi)],
        "n_boot_valid": int(len(arr)),
        "n_boot_requested": N_BOOT,
        "n_products": int(len(uniq)),
        "n_windows": int(len(y)),
        "n_oil": int(y.sum()),
        "n_lookalike": int((y == 0).sum()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "source_control.log"
    if log_path.exists():
        log_path.unlink()
    access = []

    def opened(path: Path, role: str) -> None:
        refuse(path)
        access.append({"path": str(path), "role": role})

    opened(SHARED_CSV, "shared_2022_product_list")
    opened(GPKG_DIR / "training_2022_oil_spill.gpkg", "gulfoilsar_oil_vectors")
    opened(GPKG_DIR / "training_2022_look_alike.gpkg", "gulfoilsar_lookalike_vectors")
    opened(CKPT, "local_cascade_classifier_checkpoint")

    shared = [r["product_name"] for r in csv.DictReader(SHARED_CSV.open(encoding="utf-8"))]
    if len(shared) != 65:
        raise RuntimeError(f"expected 65 shared products, got {len(shared)}")
    oil = load_layer(GPKG_DIR / "training_2022_oil_spill.gpkg", "training_2022_oil_spill")
    look = load_layer(GPKG_DIR / "training_2022_look_alike.gpkg", "training_2022_look_alike")
    look_keys = {(r["source"], r["geom_md5"]) for r in look}
    oil_keys = {(r["source"], r["geom_md5"]) for r in oil}
    conflict_oil = [r for r in oil if (r["source"], r["geom_md5"]) in look_keys]
    conflict_look = [r for r in look if (r["source"], r["geom_md5"]) in oil_keys]
    if len(conflict_oil) != 41 or len(conflict_look) != 41:
        raise RuntimeError(f"expected 41 conflict pairs, got {len(conflict_oil)} / {len(conflict_look)}")
    shared_set = set(shared)
    oil = [r for r in oil if r["source"] in shared_set and (r["source"], r["geom_md5"]) not in look_keys]
    look = [r for r in look if r["source"] in shared_set and (r["source"], r["geom_md5"]) not in oil_keys]
    log(log_path, f"shared={len(shared)} oil_after_exclude={len(oil)} look_after_exclude={len(look)} conflicts_excluded=41")

    oil_by = defaultdict(list)
    look_by = defaultdict(list)
    prod_blocks = defaultdict(set)
    for rec in oil:
        oil_by[rec["source"]].append(rec)
        prod_blocks[rec["source"]].add(geo_block(rec["centroid"]))
    for rec in look:
        look_by[rec["source"]].append(rec)
        prod_blocks[rec["source"]].add(geo_block(rec["centroid"]))

    uf = UnionFind(shared)
    by_orbit = defaultdict(list)
    for product in shared:
        by_orbit[orbit_id(product)].append(product)
    for members in by_orbit.values():
        for other in members[1:]:
            uf.union(members[0], other)
    block_members = defaultdict(list)
    for product, blocks in prod_blocks.items():
        for block in blocks:
            block_members[block].append(product)
    for members in block_members.values():
        for other in members[1:]:
            uf.union(members[0], other)
    groups = defaultdict(list)
    for product in shared:
        groups[uf.find(product)].append(product)
    group_rows = []
    for i, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])), start=1):
        members = sorted(members)
        group_rows.append(
            {
                "group_id": f"G{i:02d}",
                "n_products": len(members),
                "products": members,
                "n_oil_polygons": int(sum(len(oil_by[p]) for p in members)),
                "n_lookalike_polygons": int(sum(len(look_by[p]) for p in members)),
                "n_matched_acquisitions": int(sum(1 for p in members if oil_by[p] and look_by[p])),
            }
        )
    # Freeze groups and split before any raster decode or classifier score.
    ranked = sorted(group_rows, key=lambda r: (r["n_products"], r["group_id"]))
    held_out = ranked[0]
    development = [r for r in group_rows if r["group_id"] != held_out["group_id"]]
    split = {
        "rule": "smallest group by product count is held out; remaining groups are development",
        "seed": SEED,
        "held_out_group": held_out["group_id"],
        "development_groups": [r["group_id"] for r in development],
        "held_out_products": held_out["products"],
        "development_products": sorted(p for r in development for p in r["products"]),
        "scored_partition": "development",
        "held_out_scored": False,
    }
    freeze = {
        "n_shared_products": 65,
        "n_conflict_pairs_excluded": 41,
        "grouping": "union of same absolute orbit and shared 1-degree geographic blocks of remaining polygon centroids",
        "n_groups": len(group_rows),
        "groups": [{k: v for k, v in row.items() if k != "products"} | {"products": row["products"]} for row in group_rows],
        "split": split,
        "viable_comparison": bool(
            development
            and any(r["n_matched_acquisitions"] > 0 and r["n_oil_polygons"] > 0 and r["n_lookalike_polygons"] > 0 for r in development)
        ),
    }
    (OUT / "groups_split_freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    log(log_path, "FROZE groups and split before scoring " + json.dumps({"n_groups": len(group_rows), "held_out": held_out["group_id"], "dev_products": len(split["development_products"])}))
    if not freeze["viable_comparison"]:
        log(log_path, "STOP grouping left no viable development comparison")
        (OUT / "access_log.json").write_text(json.dumps(access, indent=2), encoding="utf-8")
        return 2

    device = torch.device("cpu")
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    model = build_classifier(ckpt.get("mode", "vh_vv"))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    log(log_path, f"loaded classifier epoch={ckpt.get('epoch')} mode={ckpt.get('mode')} device=cpu")

    rng = np.random.default_rng(SEED)
    records = []
    skipped = []
    t0 = time.time()
    for i, product in enumerate(split["development_products"], start=1):
        zpath = SAFE_DIR / f"{product}.zip"
        opened(zpath, "gulfoilsar_safe_zip")
        if not zpath.is_file():
            skipped.append({"product": product, "reason": "missing_zip"})
            continue
        with zipfile.ZipFile(zpath) as zf:
            meta = parse_annotation(zf)
            oil_pix = []
            look_pix = []
            for rec in oil_by[product]:
                geom_px = locate_polygon(rec["geom"], meta)
                if geom_px is None:
                    continue
                oil_pix.append((rec, geom_px))
            for rec in look_by[product]:
                geom_px = locate_polygon(rec["geom"], meta)
                if geom_px is None:
                    continue
                look_pix.append((rec, geom_px))

            def pure_windows(items, others):
                kept = []
                for rec, geom_px in items:
                    origin = window_origin(float(geom_px.centroid.x), float(geom_px.centroid.y), meta["n_samples"], meta["n_lines"])
                    if origin is None:
                        continue
                    left, top = origin
                    win = box(left, top, left + WINDOW, top + WINDOW)
                    if any(win.intersects(other_geom) for _, other_geom in others):
                        continue
                    kept.append((rec, left, top))
                return kept

            oil_win = pure_windows(oil_pix, look_pix)
            look_win = pure_windows(look_pix, oil_pix)
            if not oil_win or not look_win:
                skipped.append({"product": product, "reason": "no_pure_pair", "n_oil_pure": len(oil_win), "n_look_pure": len(look_win)})
                log(log_path, f"{i}/{len(split['development_products'])} {product} skip no_pure_pair oil={len(oil_win)} look={len(look_win)}")
                continue
            n_take = min(len(oil_win), len(look_win))
            oil_sel = [oil_win[j] for j in rng.choice(len(oil_win), size=n_take, replace=False)]
            look_sel = [look_win[j] for j in rng.choice(len(look_win), size=n_take, replace=False)]
            vh = read_tiff(zf, "vh")
            vv = read_tiff(zf, "vv")
            lut_vh = parse_calibration(zf, "vh")
            lut_vv = parse_calibration(zf, "vv")
            for label, selected in ((1, oil_sel), (0, look_sel)):
                for rec, left, top in selected:
                    crop_vh = calibrate_window(vh[top : top + WINDOW, left : left + WINDOW], lut_vh, top, left)
                    crop_vv = calibrate_window(vv[top : top + WINDOW, left : left + WINDOW], lut_vv, top, left)
                    img = np.stack([crop_vh, crop_vv], axis=-1)
                    with torch.inference_mode():
                        proba = model(prepare_classifier_input(img, "vh_vv")[None]).softmax(1)[0].cpu().numpy()
                    records.append(
                        {
                            "product": product,
                            "fid": rec["fid"],
                            "label": "oil" if label == 1 else "lookalike",
                            "left": left,
                            "top": top,
                            "p_no_oil": float(proba[0]),
                            "p_oil": float(proba[1]),
                            "p_lookalike": float(proba[2]),
                        }
                    )
            del vh, vv
        log(log_path, f"{i}/{len(split['development_products'])} {product} scored oil={n_take} look={n_take} elapsed={time.time()-t0:.0f}s")

    pred_path = OUT / "development_window_scores.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()) if records else ["product"])
        writer.writeheader()
        writer.writerows(records)
    y = np.array([1 if r["label"] == "oil" else 0 for r in records], dtype=np.int64)
    score = np.array([r["p_oil"] for r in records], dtype=np.float64)
    product_of = np.array([r["product"] for r in records])
    products = sorted(set(product_of.tolist()))
    if len(products) < 2 or len(np.unique(y)) < 2:
        metrics = {"status": "STOP", "reason": "development scoring left no viable oil vs look-alike comparison", "n_products": len(products)}
        (OUT / "source_control_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (OUT / "access_log.json").write_text(json.dumps(access, indent=2), encoding="utf-8")
        log(log_path, "STOP " + json.dumps(metrics))
        return 2
    metrics = bootstrap_auc(products, y, score, product_of)
    metrics.update(
        {
            "status": "SCORED",
            "classifier": "local cascade OilLookalikeClassifier vh_vv epoch 5",
            "checkpoint": str(CKPT.relative_to(ROOT)).replace("\\", "/"),
            "device": "cpu",
            "window": WINDOW,
            "calibration": "ESA GRD sigmaNought LUT, sigma0=(DN/A)^2, 10*log10, invalid DN set to 0 dB, clip [-50,10]",
            "comparison": "equal-count pure 2048 windows per development product, oil vs look-alike, class-1 probability",
            "held_out_scored": False,
            "skipped_products": skipped,
            "separates": bool(metrics["ci95"][0] > 0.50),
        }
    )
    (OUT / "source_control_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT / "access_log.json").write_text(json.dumps({"opened": access, "test_opened": False, "part_iii_opened": False}, indent=2), encoding="utf-8")
    log(log_path, "DONE " + json.dumps({k: metrics[k] for k in ("auroc", "ci95", "n_products", "n_windows", "separates")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
