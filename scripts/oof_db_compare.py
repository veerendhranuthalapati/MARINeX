"""Read-only dB comparison for the OOF task. No classifier scoring. No TEST/VAL."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.cascade.data import load_scene
from scripts.cascade_source_control_check import read_tiff

OUT = ROOT / "reports" / "oof_2026-12-27"
TILES = ROOT / "reports" / "data_audit_2026-12-26" / "tiles.csv"
CACHE = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "processed" / "sentinel1" / "cache"
SAFE_DIR = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "scenes" / "gulfoilsar_2022_shared"
SHARED_CSV = ROOT / "reports" / "gulfoilsar_2026-12-26" / "shared_2022_products.csv"
ACCESS = OUT / "access_log.txt"
PARTIAL = OUT / "db_compare_products.partial.csv"
CHUNK = 512
FIELDS = ["source", "product", "klass", "vh_p05", "vh_p50", "vh_p95", "vv_p05", "vv_p50", "vv_p95"]


def log_access(path: Path) -> None:
    text = str(path).lower()
    if any(tok in text for tok in ("13761290", "partiii", "part iii", "locked_test")):
        raise RuntimeError(f"refusing forbidden path {path}")
    with ACCESS.open("a", encoding="utf-8") as fh:
        fh.write(f"{path}\t{path.parent}\n")


def gpu_temp() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return float(out.stdout.strip().splitlines()[0])


def thermal_wait() -> None:
    temp = gpu_temp()
    if temp > 95:
        raise RuntimeError(f"GPU temperature {temp} C above 95 C")
    if temp < 86:
        return
    log(f"thermal pause at {temp} C")
    while True:
        time.sleep(10)
        temp = gpu_temp()
        if temp > 95:
            raise RuntimeError(f"GPU temperature {temp} C above 95 C")
        if temp < 80:
            log(f"thermal resume at {temp} C")
            return


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (OUT / "db_compare.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def rec_to_row(rec: dict) -> dict:
    return {
        "source": rec["source"],
        "product": rec["product"],
        "klass": rec["klass"],
        "vh_p05": rec["vh"]["p05"],
        "vh_p50": rec["vh"]["p50"],
        "vh_p95": rec["vh"]["p95"],
        "vv_p05": rec["vv"]["p05"],
        "vv_p50": rec["vv"]["p50"],
        "vv_p95": rec["vv"]["p95"],
    }


def row_to_rec(row: dict) -> dict:
    return {
        "source": row["source"],
        "product": row["product"],
        "klass": row["klass"],
        "vh": {"p05": float(row["vh_p05"]), "p50": float(row["vh_p50"]), "p95": float(row["vh_p95"])},
        "vv": {"p05": float(row["vv_p05"]), "p50": float(row["vv_p50"]), "p95": float(row["vv_p95"])},
    }


def load_partial() -> dict:
    done = {}
    if not PARTIAL.is_file():
        return done
    log_access(PARTIAL)
    with PARTIAL.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            done[(row["source"], row["product"])] = row_to_rec(row)
    return done


def append_partial(rec: dict) -> None:
    new_file = not PARTIAL.is_file()
    with PARTIAL.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(rec_to_row(rec))


def stats(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    qs = np.percentile(x, [5, 50, 95])
    return {"n": int(x.size), "p05": float(qs[0]), "p50": float(qs[1]), "p95": float(qs[2])}


def train_rows(done: dict) -> list[dict]:
    log_access(TILES)
    by = {}
    with TILES.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "TRAIN":
                continue
            by[row["sample_id"]] = row["class"]
    if len(by) != 1798:
        raise RuntimeError(f"TRAIN expected 1798 products, got {len(by)}")
    rows = []
    for i, sample_id in enumerate(sorted(by), start=1):
        key = ("REAL_S1_TRAIN", sample_id)
        if key in done:
            rows.append(done[key])
        else:
            path = CACHE / f"{sample_id}.npz"
            log_access(path)
            img, _ = load_scene(path)
            valid = ~((img[..., 0] == 0) & (img[..., 1] == 0))
            rec = {
                "source": "REAL_S1_TRAIN",
                "product": sample_id,
                "klass": by[sample_id],
                "vh": stats(img[..., 0][valid]),
                "vv": stats(img[..., 1][valid]),
            }
            append_partial(rec)
            rows.append(rec)
        if i % 200 == 0 or i == 1798:
            log(f"REAL_S1 TRAIN {i}/1798")
    return rows


def parse_cal_grid(zf: zipfile.ZipFile, pol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    name = [n for n in zf.namelist() if "calibration/calibration-" in n and f"-{pol}-" in n][0]
    root = ET.fromstring(zf.read(name))
    vectors = list(root.find("calibrationVectorList"))
    lines = np.array([float(v.find("line").text) for v in vectors], dtype=np.float64)
    pixels = np.array([float(x) for x in vectors[0].find("pixel").text.split()], dtype=np.float64)
    sigma = np.array(
        [[float(x) for x in v.find("sigmaNought").text.split()] for v in vectors],
        dtype=np.float64,
    )
    return lines, pixels, sigma


def bilinear_sigma(lines: np.ndarray, pixels: np.ndarray, grid: np.ndarray, top: int, h: int, w: int) -> np.ndarray:
    rows = np.arange(top, top + h, dtype=np.float64)
    cols = np.arange(w, dtype=np.float64)
    li = np.clip(np.searchsorted(lines, rows, side="right") - 1, 0, len(lines) - 2)
    pi = np.clip(np.searchsorted(pixels, cols, side="right") - 1, 0, len(pixels) - 2)
    ly = (rows - lines[li]) / np.maximum(lines[li + 1] - lines[li], 1e-12)
    px = (cols - pixels[pi]) / np.maximum(pixels[pi + 1] - pixels[pi], 1e-12)
    g00 = grid[li[:, None], pi[None, :]]
    g01 = grid[li[:, None], pi[None, :] + 1]
    g10 = grid[li[:, None] + 1, pi[None, :]]
    g11 = grid[li[:, None] + 1, pi[None, :] + 1]
    topv = g00 * (1.0 - px) + g01 * px
    botv = g10 * (1.0 - px) + g11 * px
    return topv * (1.0 - ly)[:, None] + botv * ly[:, None]


def calibrate_chunk(dn: np.ndarray, cal: tuple[np.ndarray, np.ndarray, np.ndarray], top: int) -> np.ndarray:
    h, w = dn.shape
    lines, pixels, grid = cal
    sigma = bilinear_sigma(lines, pixels, grid, top, h, w)
    db = np.full(dn.shape, np.nan, dtype=np.float64)
    valid = (dn > 0) & np.isfinite(sigma) & (sigma > 0)
    db[valid] = 10.0 * np.log10(np.maximum(np.square(dn[valid].astype(np.float64) / sigma[valid]), 1e-12))
    return np.clip(db, -50.0, 10.0)


def gulf_rows(done: dict) -> list[dict]:
    log_access(SHARED_CSV)
    products = [r["product_name"] for r in csv.DictReader(SHARED_CSV.open(encoding="utf-8"))]
    rows = []
    for i, product in enumerate(products, start=1):
        key = ("GulfOilSAR_2022_shared", product)
        if key in done:
            rows.append(done[key])
            log(f"GulfOilSAR {i}/{len(products)} {product} resume")
            continue
        thermal_wait()
        zpath = SAFE_DIR / f"{product}.zip"
        log_access(zpath)
        with zipfile.ZipFile(zpath) as zf:
            vh = read_tiff(zf, "vh")
            vv = read_tiff(zf, "vv")
            lut_vh = parse_cal_grid(zf, "vh")
            lut_vv = parse_cal_grid(zf, "vv")
        vh_vals, vv_vals = [], []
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
            "klass": "mixed",
            "vh": stats(np.concatenate(vh_vals)),
            "vv": stats(np.concatenate(vv_vals)),
        }
        append_partial(rec)
        rows.append(rec)
        log(f"GulfOilSAR {i}/{len(products)} {product}")
        del vh, vv
    return rows


def summarize(rows: list[dict], channel: str) -> dict:
    p50 = np.array([r[channel]["p50"] for r in rows])
    p05 = np.array([r[channel]["p05"] for r in rows])
    p95 = np.array([r[channel]["p95"] for r in rows])
    return {
        "n_products": len(rows),
        "median_p50": float(np.median(p50)),
        "median_p05": float(np.median(p05)),
        "median_p95": float(np.median(p95)),
        "p05_of_p50": float(np.percentile(p50, 5)),
        "p95_of_p50": float(np.percentile(p50, 95)),
    }


def draw_hist(real: list[dict], gulf: list[dict], path: Path) -> None:
    canvas = np.full((720, 1100, 3), 255, dtype=np.uint8)
    bins = np.linspace(-40, -10, 31)
    panels = [("VH product median dB", "vh"), ("VV product median dB", "vv")]
    for i, (title, ch) in enumerate(panels):
        x0, y0, w, h = 60, 80 + i * 320, 980, 240
        r = np.array([row[ch]["p50"] for row in real])
        g = np.array([row[ch]["p50"] for row in gulf])
        hr, _ = np.histogram(r, bins=bins)
        hg, _ = np.histogram(g, bins=bins)
        peak = max(hr.max(), hg.max(), 1)
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (0, 0, 0), 1)
        bw = w / len(hr)
        for j, (a, b) in enumerate(zip(hr, hg)):
            xa = int(x0 + j * bw)
            cv2.rectangle(canvas, (xa, y0 + h - int(a / peak * (h - 10))), (int(xa + bw * 0.45), y0 + h), (180, 90, 20), -1)
            cv2.rectangle(canvas, (int(xa + bw * 0.5), y0 + h - int(b / peak * (h - 10))), (int(xa + bw * 0.95), y0 + h), (20, 120, 40), -1)
        cv2.putText(canvas, title, (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(canvas, "blue=REAL_S1 TRAIN  green=GulfOilSAR shared 2022", (x0, y0 + h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        cv2.putText(canvas, "-40 dB", (x0, y0 + h + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.putText(canvas, "-10 dB", (x0 + w - 70, y0 + h + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), canvas)


def main() -> int:
    if (OUT / "DB_COMPARISON.md").exists():
        raise RuntimeError("DB_COMPARISON.md already exists; refusing to overwrite")
    log("start dB comparison; no classifier scoring")
    done = load_partial()
    real = train_rows(done)
    gulf = gulf_rows(done)
    oil = [r for r in real if r["klass"] == "oil"]
    look = [r for r in real if r["klass"] == "lookalike"]
    clean = [r for r in real if r["klass"] == "no_oil"]
    fig = OUT / "db_median_histogram.png"
    draw_hist(real, gulf, fig)
    with (OUT / "db_compare_products.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["source", "product", "klass", "vh_p05", "vh_p50", "vh_p95", "vv_p05", "vv_p50", "vv_p95"])
        writer.writeheader()
        for rec in real + gulf:
            writer.writerow(
                {
                    "source": rec["source"],
                    "product": rec["product"],
                    "klass": rec["klass"],
                    "vh_p05": rec["vh"]["p05"],
                    "vh_p50": rec["vh"]["p50"],
                    "vh_p95": rec["vh"]["p95"],
                    "vv_p05": rec["vv"]["p05"],
                    "vv_p50": rec["vv"]["p50"],
                    "vv_p95": rec["vv"]["p95"],
                }
            )
    rs = {ch: summarize(real, ch) for ch in ("vh", "vv")}
    gs = {ch: summarize(gulf, ch) for ch in ("vh", "vv")}
    lines = [
        "# dB distribution comparison | 27 December 2026",
        "",
        "Read-only. No classifier scoring. REAL_S1 TRAIN cache versus GulfOilSAR shared 2022 products. VAL, TEST and Part III were not loaded.",
        "",
        "REAL_S1 values are cache Sigma0 dB after clip [-50, 10], joint zeros excluded. GulfOilSAR values are ESA sigmaNought-calibrated Sigma0 dB, with bilinear interpolation on the calibration line/pixel grid, invalid DN excluded, then clipped to [-50, 10].",
        "",
        "Per-product median and 5th/95th percentiles were computed first. The table reports the median across products of those per-product statistics.",
        "",
        "| Source | Products | VH p05 | VH median | VH p95 | VV p05 | VV median | VV p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| REAL_S1 TRAIN | {rs['vh']['n_products']} | {rs['vh']['median_p05']:.3f} | {rs['vh']['median_p50']:.3f} | {rs['vh']['median_p95']:.3f} | {rs['vv']['median_p05']:.3f} | {rs['vv']['median_p50']:.3f} | {rs['vv']['median_p95']:.3f} |",
        f"| GulfOilSAR shared 2022 | {gs['vh']['n_products']} | {gs['vh']['median_p05']:.3f} | {gs['vh']['median_p50']:.3f} | {gs['vh']['median_p95']:.3f} | {gs['vv']['median_p05']:.3f} | {gs['vv']['median_p50']:.3f} | {gs['vv']['median_p95']:.3f} |",
        "",
        f"Median VH shift, GulfOilSAR minus REAL_S1: {gs['vh']['median_p50'] - rs['vh']['median_p50']:.3f} dB.",
        f"Median VV shift, GulfOilSAR minus REAL_S1: {gs['vv']['median_p50'] - rs['vv']['median_p50']:.3f} dB.",
        "",
        "REAL_S1 TRAIN class medians of product medians:",
        "",
        f"- oil VH/VV: {summarize(oil, 'vh')['median_p50']:.3f} / {summarize(oil, 'vv')['median_p50']:.3f}",
        f"- look-alike VH/VV: {summarize(look, 'vh')['median_p50']:.3f} / {summarize(look, 'vv')['median_p50']:.3f}",
        f"- no-oil VH/VV: {summarize(clean, 'vh')['median_p50']:.3f} / {summarize(clean, 'vv')['median_p50']:.3f}",
        "",
        "Figure: `db_median_histogram.png`. Product table: `db_compare_products.csv`.",
        "",
    ]
    (OUT / "DB_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
