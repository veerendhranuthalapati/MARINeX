"""Compare REAL_S1 TRAIN and GulfOilSAR Sigma0 dB distributions. No model scoring.

REAL_S1 TEST and Part III are never opened. GulfOilSAR values use the same ESA
sigmaNought conversion as the source-control check.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.cascade.data import iter_split, load_scene
from scripts.cascade_source_control_check import parse_calibration, read_tiff

OUT = ROOT / "reports" / "cascade_revision_2026-12-27"
SAFE_DIR = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "scenes" / "gulfoilsar_2022_shared"
SHARED_CSV = ROOT / "reports" / "gulfoilsar_2026-12-26" / "shared_2022_products.csv"
BINS = np.linspace(-50.0, 10.0, 121)
CHUNK = 512


def log(path: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def channel_stats(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    qs = np.percentile(x, [5, 25, 50, 75, 95])
    hist, _ = np.histogram(np.clip(x, -50.0, 10.0), bins=BINS)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "p05": float(qs[0]),
        "p25": float(qs[1]),
        "p50": float(qs[2]),
        "p75": float(qs[3]),
        "p95": float(qs[4]),
        "hist": hist.astype(np.int64).tolist(),
    }


def summarize_products(rows: list[dict], channel: str) -> dict:
    med = np.array([r[channel]["p50"] for r in rows], dtype=np.float64)
    mean = np.array([r[channel]["mean"] for r in rows], dtype=np.float64)
    return {
        "n_products": len(rows),
        "median_of_product_medians": float(np.median(med)),
        "p05_of_product_medians": float(np.percentile(med, 5)),
        "p95_of_product_medians": float(np.percentile(med, 95)),
        "median_of_product_means": float(np.median(mean)),
        "mean_of_product_means": float(mean.mean()),
    }


def real_s1_rows(log_path: Path) -> list[dict]:
    rows = []
    for i, row in enumerate(iter_split("TRAIN"), start=1):
        img, _ = load_scene(row["path"])
        valid = ~((img[..., 0] == 0) & (img[..., 1] == 0))
        rec = {
            "source": "REAL_S1_TRAIN",
            "product": row["sample_id"],
            "klass": row["klass"],
            "archive": "8346860" if row["klass"] == "oil" else "8253899",
            "vh": channel_stats(img[..., 0][valid]),
            "vv": channel_stats(img[..., 1][valid]),
        }
        rows.append(rec)
        if i % 200 == 0 or i == 1798:
            log(log_path, f"REAL_S1 TRAIN {i}/1798")
    return rows


def calibrate_chunk(dn: np.ndarray, lut, top: int) -> np.ndarray:
    h, w = dn.shape
    lines = np.arange(top, top + h, dtype=np.float64)
    pixels = np.arange(w, dtype=np.float64)
    grid_l, grid_p = np.meshgrid(lines, pixels, indexing="ij")
    sigma = lut(np.c_[grid_l.ravel(), grid_p.ravel()]).reshape(h, w)
    db = np.full(dn.shape, np.nan, dtype=np.float64)
    valid = (dn > 0) & np.isfinite(sigma) & (sigma > 0)
    db[valid] = 10.0 * np.log10(np.maximum(np.square(dn[valid].astype(np.float64) / sigma[valid]), 1e-12))
    return db


def gulfoilsar_rows(log_path: Path) -> list[dict]:
    products = [r["product_name"] for r in csv.DictReader(SHARED_CSV.open(encoding="utf-8"))]
    rows = []
    for i, product in enumerate(products, start=1):
        zpath = SAFE_DIR / f"{product}.zip"
        with zipfile.ZipFile(zpath) as zf:
            vh = read_tiff(zf, "vh")
            vv = read_tiff(zf, "vv")
            lut_vh = parse_calibration(zf, "vh")
            lut_vv = parse_calibration(zf, "vv")
        vh_vals = []
        vv_vals = []
        for top in range(0, vh.shape[0], CHUNK):
            sl = slice(top, min(top + CHUNK, vh.shape[0]))
            db_vh = calibrate_chunk(vh[sl], lut_vh, top)
            db_vv = calibrate_chunk(vv[sl], lut_vv, top)
            valid = np.isfinite(db_vh) & np.isfinite(db_vv)
            vh_vals.append(db_vh[valid])
            vv_vals.append(db_vv[valid])
        rec = {
            "source": "GulfOilSAR_2022_shared",
            "product": product,
            "klass": "mixed_oil_lookalike",
            "archive": "gulfoilsar",
            "vh": channel_stats(np.concatenate(vh_vals)),
            "vv": channel_stats(np.concatenate(vv_vals)),
        }
        rows.append(rec)
        log(log_path, f"GulfOilSAR {i}/{len(products)} {product} vh_p50={rec['vh']['p50']:.3f} vv_p50={rec['vv']['p50']:.3f}")
        del vh, vv
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "db_compare.log"
    if log_path.exists():
        log_path.unlink()
    log(log_path, "start dB comparison; no classifier scoring; TRAIN and GulfOilSAR only")
    real = real_s1_rows(log_path)
    gulf = gulfoilsar_rows(log_path)
    oil = [r for r in real if r["klass"] == "oil"]
    look = [r for r in real if r["klass"] == "lookalike"]
    clean = [r for r in real if r["klass"] == "no_oil"]
    summary = {
        "scope": "REAL_S1 TRAIN cache versus GulfOilSAR shared 2022 SAFE products",
        "classifier_scored": False,
        "val_loaded": False,
        "test_opened": False,
        "part_iii_opened": False,
        "real_s1_train": {
            "all": {"vh": summarize_products(real, "vh"), "vv": summarize_products(real, "vv")},
            "oil_8346860": {"vh": summarize_products(oil, "vh"), "vv": summarize_products(oil, "vv")},
            "lookalike_8253899": {"vh": summarize_products(look, "vh"), "vv": summarize_products(look, "vv")},
            "no_oil_8253899": {"vh": summarize_products(clean, "vh"), "vv": summarize_products(clean, "vv")},
        },
        "gulfoilsar_shared_2022": {"vh": summarize_products(gulf, "vh"), "vv": summarize_products(gulf, "vv")},
        "median_shift_gulf_minus_real_s1": {
            "vh": summarize_products(gulf, "vh")["median_of_product_medians"]
            - summarize_products(real, "vh")["median_of_product_medians"],
            "vv": summarize_products(gulf, "vv")["median_of_product_medians"]
            - summarize_products(real, "vv")["median_of_product_medians"],
        },
    }
    (OUT / "db_compare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT / "db_compare_products.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "source",
                "product",
                "klass",
                "archive",
                "vh_n",
                "vh_mean",
                "vh_p50",
                "vh_p05",
                "vh_p95",
                "vv_n",
                "vv_mean",
                "vv_p50",
                "vv_p05",
                "vv_p95",
            ],
        )
        writer.writeheader()
        for rec in real + gulf:
            writer.writerow(
                {
                    "source": rec["source"],
                    "product": rec["product"],
                    "klass": rec["klass"],
                    "archive": rec["archive"],
                    "vh_n": rec["vh"]["n"],
                    "vh_mean": rec["vh"]["mean"],
                    "vh_p50": rec["vh"]["p50"],
                    "vh_p05": rec["vh"]["p05"],
                    "vh_p95": rec["vh"]["p95"],
                    "vv_n": rec["vv"]["n"],
                    "vv_mean": rec["vv"]["mean"],
                    "vv_p50": rec["vv"]["p50"],
                    "vv_p05": rec["vv"]["p05"],
                    "vv_p95": rec["vv"]["p95"],
                }
            )
    log(log_path, "DONE " + json.dumps(summary["median_shift_gulf_minus_real_s1"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
