"""Run the 10 pre-registered G01 GulfOilSAR products through SNAP + dB gate + S1 alone & soft gate.

CPU only. No tuning. No swaps. Deletes only its own temporary GeoTIFF intermediate
after scoring each scene and enforces >= 5 GB free on C:. Never touches G02, TEST,
or Part III.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2
import numpy as np
import tifffile
import torch
from shapely import wkb
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

from ml.cascade.classifier import build_classifier, prepare_classifier_input
from ml.cascade.gates import soft_gate
from ml.cascade.infer import load_s1, load_s1_refs, prepare_segmenter_image, reconstruct_map

GPT = Path(r"C:\Users\veere\esa-snap\bin\gpt.exe")
GRAPH_TEMPLATE = REPO / "configs" / "snap" / "gulfoilsar_14fe_subset_real_s1_parity.xml"
SAFE_DIR = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "scenes" / "gulfoilsar_2022_shared"
GPKG_DIR = REPO / "data" / "datasets" / "gulfofsar"
OUT_DIR = REPO / "reports" / "gulfoilsar_11scene_snap_diag_2026-12-27"
SCRATCH = Path(r"C:\Users\veere\.gemini\antigravity\brain\b07bd4fb-fb66-46cd-8627-cb5bb299bbb2\scratch")
TRAIN_DB_CSV = REPO / "reports" / "oof_2026-12-27" / "db_compare_products.partial.csv"
CLF_CKPT = REPO / "experiments" / "runs_new" / "cascade_2026-12-26" / "classifier_vh_vv" / "checkpoint_best.pt"
G02_FORBIDDEN = "S1A_IW_GRDH_1SDV_20220930T135205_20220930T135234_045235_05682E_94EF"
BLOCK = 2048
THRESHOLD = 0.50


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def load_train_distributions() -> dict[str, np.ndarray]:
    rows = [r for r in csv.DictReader(TRAIN_DB_CSV.open(encoding="utf-8")) if r["source"] == "REAL_S1_TRAIN"]
    assert len(rows) == 1798
    return {
        k: np.array([float(r[k]) for r in rows], dtype=np.float64)
        for k in ("vh_p05", "vh_p50", "vh_p95", "vv_p05", "vv_p50", "vv_p95")
    }


def load_clean_labels(product: str, clip_geom):
    import hashlib

    def fetch(gpkg: Path, table: str):
        con = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro", uri=True)
        rows = []
        for fid, geom in con.execute(f"SELECT fid, geom FROM {table} WHERE source = ?", (product,)):
            rows.append((int(fid), hashlib.md5(geom).hexdigest(), wkb.loads(gpkg_wkb(geom))))
        con.close()
        return rows

    oil_all = fetch(GPKG_DIR / "training_2022_oil_spill.gpkg", "training_2022_oil_spill")
    look_all = fetch(GPKG_DIR / "training_2022_look_alike.gpkg", "training_2022_look_alike")
    conflicts = {m for _, m, _ in oil_all} & {m for _, m, _ in look_all}
    oil = [{"fid": f, "geom": g.intersection(clip_geom)} for f, m, g in oil_all if m not in conflicts and g.intersects(clip_geom)]
    look = [{"fid": f, "geom": g.intersection(clip_geom)} for f, m, g in look_all if m not in conflicts and g.intersects(clip_geom)]
    return oil, look


def lonlat_to_px(geom, mt):
    dx, x0, dy, y0 = mt[0], mt[3], mt[5], mt[7]
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    res = []
    for poly in polys:
        xs, ys = poly.exterior.coords.xy
        cols = (np.asarray(xs) - x0) / dx
        rows = (np.asarray(ys) - y0) / dy
        res.append(np.round(np.c_[cols, rows]).astype(np.int32))
    return res


def load_clf():
    clf = build_classifier("vh_vv")
    ck = torch.load(CLF_CKPT, map_location="cpu", weights_only=False)
    clf.load_state_dict(ck.get("model_state_dict", ck))
    return clf.eval()


def eval_scene_db(arr: np.ndarray, valid: np.ndarray, train_dists: dict[str, np.ndarray]) -> dict:
    vh = np.clip(arr[..., 0][valid], -50.0, 10.0)
    vv = np.clip(arr[..., 1][valid], -50.0, 10.0)
    qh = np.percentile(vh, [5, 50, 95])
    qv = np.percentile(vv, [5, 50, 95])
    stats = {
        "vh_p05": float(qh[0]), "vh_p50": float(qh[1]), "vh_p95": float(qh[2]),
        "vv_p05": float(qv[0]), "vv_p50": float(qv[1]), "vv_p95": float(qv[2]),
    }
    ranks = {}
    inside = {}
    for k, v in stats.items():
        d = train_dists[k]
        q05, q95 = np.percentile(d, [5, 95])
        ranks[k] = round(float((d <= v).mean() * 100.0), 1)
        inside[k] = bool(q05 <= v <= q95)
    return {
        "percentiles": {k: round(v, 3) for k, v in stats.items()},
        "ranks_pct": ranks,
        "inside_5_95": inside,
        "gate_pass": bool(all(inside.values())),
        "vh_le_m50_frac": round(float((arr[..., 0][valid] <= -50.0).mean()), 5),
    }


def score_tif(tif_path: Path, product: str, s1, clf, refs, train_dists: dict[str, np.ndarray]) -> dict:
    with tifffile.TiffFile(tif_path) as tf:
        arr = tf.pages[0].asarray().astype(np.float32)
        mt = tf.pages[0].tags[34264].value
    if arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[2] != 2:
        arr = np.transpose(arr, (1, 2, 0))
    h, w, c = arr.shape
    if c != 2:
        return {"status": "BAD_CHANNELS", "shape": list(arr.shape)}
    valid = np.isfinite(arr[..., 0]) & np.isfinite(arr[..., 1]) & ~((arr[..., 0] == 0) & (arr[..., 1] == 0))
    if not valid.any():
        return {"status": "ALL_INVALID", "shape": list(arr.shape)}
    db_gate = eval_scene_db(arr, valid, train_dists)
    arr_clean = np.where(valid[..., None], arr, 0.0).astype(np.float32)

    lon0, lat1 = float(mt[3]), float(mt[7])
    lon1, lat0 = float(mt[0] * w + mt[3]), float(mt[5] * h + mt[7])
    clip_box = box(min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1))
    oil_labels, look_labels = load_clean_labels(product, clip_box)

    if h < BLOCK or w < BLOCK:
        return {
            "status": "TOO_SMALL_FOR_2048",
            "shape": [h, w],
            "valid_fraction": round(float(valid.mean()), 4),
            "db_gate": db_gate,
            "n_oil_in_subset": len(oil_labels),
            "n_look_in_subset": len(look_labels),
        }

    r_starts = [0, h - BLOCK] if h > BLOCK else [0]
    c_starts = [0, w - BLOCK] if w > BLOCK else [0]
    s1_sum = np.zeros((h, w), dtype=np.float64)
    sg_sum = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.int32)
    blocks = []
    t_inf = time.perf_counter()
    for bi, (r0, c0) in enumerate([(r, col) for r in r_starts for col in c_starts], 1):
        sub = np.clip(arr_clean[r0 : r0 + BLOCK, c0 : c0 + BLOCK, :], -50.0, 10.0)
        sub_v = valid[r0 : r0 + BLOCK, c0 : c0 + BLOCK]
        if not sub_v.any():
            blocks.append({"block": bi, "row": r0, "col": c0, "valid_frac": 0.0, "p_oil": None})
            continue
        t0 = time.perf_counter()
        prep = prepare_segmenter_image(sub, "s1", refs)
        s1_p = reconstruct_map(s1, prep, device="cpu", batch_size=8)
        cx = prepare_classifier_input(sub, "vh_vv").unsqueeze(0)
        with torch.inference_mode():
            sp = clf(cx).softmax(dim=1)[0].cpu().numpy()
        sg_p = soft_gate(s1_p, sp)
        s1_p[~sub_v] = 0.0
        sg_p[~sub_v] = 0.0
        s1_sum[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += s1_p
        sg_sum[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += sg_p
        cnt[r0 : r0 + BLOCK, c0 : c0 + BLOCK] += 1
        blocks.append({
            "block": bi,
            "row": r0,
            "col": c0,
            "valid_frac": round(float(sub_v.mean()), 3),
            "p_oil": round(float(sp[1]), 4),
            "p_lookalike": round(float(sp[2]), 4),
            "p_no_oil": round(float(sp[0]), 4),
            "cpu_s": round(time.perf_counter() - t0, 2),
        })
    inf_s = time.perf_counter() - t_inf

    s1_prob = np.zeros((h, w), dtype=np.float32)
    sg_prob = np.zeros((h, w), dtype=np.float32)
    cov = cnt > 0
    s1_prob[cov] = (s1_sum[cov] / cnt[cov]).astype(np.float32)
    sg_prob[cov] = (sg_sum[cov] / cnt[cov]).astype(np.float32)
    s1_bin = (s1_prob >= np.float32(THRESHOLD)) & valid
    sg_bin = (sg_prob >= np.float32(THRESHOLD)) & valid

    oil_mask = np.zeros((h, w), dtype=np.uint8)
    per_oil = []
    for item in oil_labels:
        single = np.zeros((h, w), dtype=np.uint8)
        for pts in lonlat_to_px(item["geom"], mt):
            cv2.fillPoly(oil_mask, [pts], 1)
            cv2.fillPoly(single, [pts], 1)
        sb = (single > 0) & valid
        area = int(sb.sum())
        if area == 0:
            continue
        per_oil.append({
            "fid": item["fid"],
            "valid_px": area,
            "s1_cov": round(int((sb & s1_bin).sum()) / area, 4),
            "sg_cov": round(int((sb & sg_bin).sum()) / area, 4),
        })
    look_mask = np.zeros((h, w), dtype=np.uint8)
    for item in look_labels:
        for pts in lonlat_to_px(item["geom"], mt):
            cv2.fillPoly(look_mask, [pts], 1)
    oil_b = (oil_mask > 0) & valid
    look_b = (look_mask > 0) & valid

    def metrics(pred_b: np.ndarray) -> dict:
        tp = int((pred_b & oil_b).sum())
        fp = int((pred_b & ~oil_b).sum())
        fn = int((~pred_b & oil_b).sum())
        fpl = int((pred_b & look_b).sum())
        return {
            "tp": tp, "fp": fp, "fn": fn, "fp_on_lookalike": fpl,
            "look_fpr": round(fpl / max(int(look_b.sum()), 1), 4) if look_b.any() else None,
            "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "oil_polys_hit": sum(1 for o in per_oil if (o["s1_cov"] if pred_b is s1_bin else o["sg_cov"]) > 0),
        }

    return {
        "status": "OK" if db_gate["gate_pass"] else "OK_OUTSIDE_DB_GATE",
        "shape": [h, w],
        "valid_fraction": round(float(valid.mean()), 4),
        "db_gate": db_gate,
        "n_oil_in_subset": len(per_oil),
        "n_look_in_subset": len(look_labels),
        "oil_label_px": int(oil_b.sum()),
        "look_label_px": int(look_b.sum()),
        "inference_cpu_s": round(inf_s, 2),
        "blocks": blocks,
        "s1_alone": metrics(s1_bin),
        "soft_gate": metrics(sg_bin),
        "per_oil_polygon": per_oil,
    }


def main() -> int:
    prereg = json.loads((OUT_DIR / "selected_10_g01.json").read_text(encoding="utf-8"))
    selected = prereg["selected"]
    assert len(selected) == 10

    base_xml = GRAPH_TEMPLATE.read_text(encoding="utf-8")
    train_dists = load_train_distributions()
    s1 = load_s1("cpu")
    clf = load_clf()
    refs = load_s1_refs()

    results = []
    for idx, entry in enumerate(selected, 1):
        prod = entry["product"]
        assert prod != G02_FORBIDDEN, "Refusing G02!"
        free_gb = shutil.disk_usage("C:/").free / (1024 ** 3)
        if free_gb < 5.0:
            results.append({"idx": idx, "product": prod, "status": "ABORTED_LOW_DISK", "free_gb": round(free_gb, 2)})
            print(f"[{idx}/10] ABORTED low disk ({free_gb:.2f} GB free)", flush=True)
            break

        zpath = SAFE_DIR / f"{prod}.zip"
        tmp_xml = SCRATCH / f"tmp_graph_{idx:02d}.xml"
        tmp_tif = SCRATCH / f"tmp_g01_{idx:02d}.tif"
        old_wkt = "POLYGON((48.20 29.00, 48.46 29.00, 48.46 29.26, 48.20 29.26, 48.20 29.00))"
        assert old_wkt in base_xml
        tmp_xml.write_text(base_xml.replace(old_wkt, entry["subset_wkt"]), encoding="utf-8")

        t_snap = time.perf_counter()
        print(f"[{idx:2d}/10] SNAP {prod} (free={free_gb:.1f} GB) ...", flush=True)
        try:
            proc = subprocess.run(
                [str(GPT), str(tmp_xml), f"-Pinput={zpath}", f"-Poutput={tmp_tif}", "-q", "4", "-c", "2G"],
                capture_output=True, text=True, timeout=600,
            )
            snap_s = time.perf_counter() - t_snap
            if proc.returncode != 0 or not tmp_tif.is_file():
                rec = {
                    "idx": idx,
                    "product": prod,
                    "acq_time": entry["acq_time"],
                    "status": "SNAP_FAILED",
                    "rc": proc.returncode,
                    "snap_s": round(snap_s, 1),
                    "stderr_tail": (proc.stderr or proc.stdout)[-400:],
                }
            else:
                rec = {
                    "idx": idx,
                    "product": prod,
                    "acq_time": entry["acq_time"],
                    "snap_s": round(snap_s, 1),
                    **score_tif(tmp_tif, prod, s1, clf, refs, train_dists),
                }
        except Exception as exc:
            rec = {
                "idx": idx,
                "product": prod,
                "acq_time": entry["acq_time"],
                "status": "ERROR",
                "error": str(exc),
            }
        finally:
            for p in (tmp_tif, tmp_xml):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

        results.append(rec)
        # Incremental checkpoint after every scene
        (OUT_DIR / "results_10_g01.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if "s1_alone" in rec:
            poils = [b["p_oil"] for b in rec["blocks"]]
            print(
                f"   -> {rec['status']} snap={rec['snap_s']}s shape={rec['shape']} "
                f"dB_ok={rec['db_gate']['gate_pass']} p_oil={poils} "
                f"S1(TP={rec['s1_alone']['tp']},FP={rec['s1_alone']['fp']},FN={rec['s1_alone']['fn']},LFP={rec['s1_alone']['fp_on_lookalike']}) "
                f"SG(TP={rec['soft_gate']['tp']},FP={rec['soft_gate']['fp']},FN={rec['soft_gate']['fn']})",
                flush=True,
            )
        else:
            print(f"   -> {rec['status']} ({rec.get('error') or rec.get('stderr_tail','')[:120]})", flush=True)

    print("DONE. Free C: GB:", round(shutil.disk_usage("C:/").free / (1024 ** 3), 2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
