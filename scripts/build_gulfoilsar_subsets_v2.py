"""Build compact 2048x2048 float16 GulfOilSAR subsets using the frozen SNAP graph.

Supports resumable ``--split VAL`` / ``--split TRAIN`` and ``--score-val-baseline``.
CPU only. Deletes each temp GeoTIFF immediately after saving its compact .npz.
Enforces >= 5 GB free on C:. Never touches G02, TEST, or Part III.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

from ml.cascade.classifier import build_classifier, prepare_classifier_input
from ml.cascade.gates import soft_gate
from ml.cascade.infer import load_s1, load_s1_refs, prepare_segmenter_image, reconstruct_map

DATA_ROOT = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data")
SAFE_DIR = DATA_ROOT / "scenes" / "gulfoilsar_2022_shared"
CACHE_DIR = DATA_ROOT / "processed" / "gulfoilsar_retrain_v2"
GPKG_DIR = REPO / "data" / "datasets" / "gulfofsar"
PLAN_DIR = REPO / "reports" / "gulfoilsar_retrain_plan_2026-12-27"
PLAN_JSON = PLAN_DIR / "subsets_plan_v2.json"
GPT = Path(r"C:\Users\veere\esa-snap\bin\gpt.exe")
GRAPH_TEMPLATE = REPO / "configs" / "snap" / "gulfoilsar_14fe_subset_real_s1_parity.xml"
OLD_WKT = "POLYGON((48.20 29.00, 48.46 29.00, 48.46 29.26, 48.20 29.26, 48.20 29.00))"
CLF_CKPT = REPO / "experiments" / "runs_new" / "cascade_2026-12-26" / "classifier_vh_vv" / "checkpoint_best.pt"
SCRATCH = Path(r"C:\Users\veere\.gemini\antigravity\brain\b07bd4fb-fb66-46cd-8627-cb5bb299bbb2\scratch")
G02_FORBIDDEN = "S1A_IW_GRDH_1SDV_20220930T135205_20220930T135234_045235_05682E_94EF"
BLOCK = 2048
THRESHOLD = 0.50


def gpkg_wkb(blob: bytes) -> bytes:
    env = (blob[3] >> 1) & 7
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :]


def load_clean_polys(product: str, clip_geom):
    def fetch(gpkg: Path, table: str):
        con = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro", uri=True)
        rows = [(int(fid), hashlib.md5(geom).hexdigest(), wkb.loads(gpkg_wkb(geom)))
                for fid, geom in con.execute(f"SELECT fid, geom FROM {table} WHERE source = ?", (product,))]
        con.close()
        return rows

    oil_all = fetch(GPKG_DIR / "training_2022_oil_spill.gpkg", "training_2022_oil_spill")
    look_all = fetch(GPKG_DIR / "training_2022_look_alike.gpkg", "training_2022_look_alike")
    conflicts = {m for _, m, _ in oil_all} & {m for _, m, _ in look_all}
    oil = [g.intersection(clip_geom) for _, m, g in oil_all if m not in conflicts and g.intersects(clip_geom)]
    look = [g.intersection(clip_geom) for _, m, g in look_all if m not in conflicts and g.intersects(clip_geom)]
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


def subset_id(entry: dict) -> str:
    return f"{entry['split']}_{entry['product'][-4:]}_{entry['subset_type']}"


def classify_tier(oil_px: int, look_px: int) -> tuple[str, int | None]:
    if oil_px > 0 and look_px == 0:
        return "pure_oil", 1
    if oil_px > 0 and look_px > 0:
        return "mixed_oil_look", 1
    if oil_px == 0 and look_px > 0:
        return "lookalike_only", 2
    return "unlabeled_water", None


def build_split(split_name: str, limit: int | None = None) -> list[dict]:
    plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    entries = plan["val_subsets"] if split_name == "VAL" else plan["train_subsets"]
    if limit is not None:
        entries = entries[:limit]
    out_dir = CACHE_DIR / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    base_xml = GRAPH_TEMPLATE.read_text(encoding="utf-8")
    assert OLD_WKT in base_xml

    manifest_path = out_dir / "manifest.jsonl"
    existing = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["subset_id"]] = rec

    records = []
    for idx, entry in enumerate(entries, 1):
        sid = subset_id(entry)
        prod = entry["product"]
        assert prod != G02_FORBIDDEN, "Refusing G02!"
        npz_path = out_dir / f"{sid}.npz"
        if sid in existing and npz_path.is_file():
            records.append(existing[sid])
            print(f"[{idx:3d}/{len(entries)}] RESUME {sid} tier={existing[sid]['label_tier']}", flush=True)
            continue

        free_gb = shutil.disk_usage("C:/").free / (1024 ** 3)
        if free_gb < 5.0:
            print(f"[{idx:3d}/{len(entries)}] STOP low disk ({free_gb:.2f} GB free)", flush=True)
            break

        tmp_xml = SCRATCH / f"build_{sid}.xml"
        tmp_tif = SCRATCH / f"build_{sid}.tif"
        tmp_xml.write_text(base_xml.replace(OLD_WKT, entry["wkt"]), encoding="utf-8")
        zpath = SAFE_DIR / f"{prod}.zip"
        t0 = time.perf_counter()
        print(f"[{idx:3d}/{len(entries)}] SNAP {sid} ({entry['subset_type']}, free={free_gb:.1f} GB) ...", flush=True)
        try:
            proc = subprocess.run(
                [str(GPT), str(tmp_xml), f"-Pinput={zpath}", f"-Poutput={tmp_tif}", "-q", "4", "-c", "2G"],
                capture_output=True, text=True, timeout=600,
            )
            snap_s = time.perf_counter() - t0
            if proc.returncode != 0 or not tmp_tif.is_file():
                rec = {"subset_id": sid, "product": prod, "split": split_name, "subset_type": entry["subset_type"],
                       "status": "SNAP_FAILED", "snap_s": round(snap_s, 1), "error": (proc.stderr or proc.stdout)[-250:]}
                records.append(rec)
                with manifest_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"   -> SNAP_FAILED ({snap_s:.1f}s)", flush=True)
                continue

            with tifffile.TiffFile(tmp_tif) as tf:
                arr = tf.pages[0].asarray().astype(np.float32)
                mt = tf.pages[0].tags[34264].value
            if arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[2] != 2:
                arr = np.transpose(arr, (1, 2, 0))
            h, w, c = arr.shape
            if c != 2 or h < BLOCK or w < BLOCK:
                rec = {"subset_id": sid, "product": prod, "split": split_name, "subset_type": entry["subset_type"],
                       "status": "TOO_SMALL", "shape": [h, w], "snap_s": round(snap_s, 1)}
                records.append(rec)
                with manifest_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"   -> TOO_SMALL {arr.shape}", flush=True)
                continue

            # Center crop 2048x2048 block so oil/look-alike anchors stay centered
            r0 = (h - BLOCK) // 2
            c0 = (w - BLOCK) // 2
            crop = arr[r0 : r0 + BLOCK, c0 : c0 + BLOCK, :]
            valid = np.isfinite(crop[..., 0]) & np.isfinite(crop[..., 1]) & ~((crop[..., 0] == 0) & (crop[..., 1] == 0))
            crop_clean = np.where(valid[..., None], np.clip(crop, -50.0, 10.0), 0.0).astype(np.float16)

            # Update affine origin for the 2048x2048 crop
            mt_crop = list(mt)
            mt_crop[3] = float(mt[3] + mt[0] * c0)
            mt_crop[7] = float(mt[7] + mt[5] * r0)
            lon0, lat1 = mt_crop[3], mt_crop[7]
            lon1, lat0 = mt_crop[3] + mt_crop[0] * BLOCK, mt_crop[7] + mt_crop[5] * BLOCK
            clip_box = box(min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1))
            oil_polys, look_polys = load_clean_polys(prod, clip_box)

            oil_mask = np.zeros((BLOCK, BLOCK), dtype=np.uint8)
            for g in oil_polys:
                for pts in lonlat_to_px(g, mt_crop):
                    cv2.fillPoly(oil_mask, [pts], 1)
            look_mask = np.zeros((BLOCK, BLOCK), dtype=np.uint8)
            for g in look_polys:
                for pts in lonlat_to_px(g, mt_crop):
                    cv2.fillPoly(look_mask, [pts], 1)

            oil_px = int(((oil_mask > 0) & valid).sum())
            look_px = int(((look_mask > 0) & valid).sum())
            tier, cls_label = classify_tier(oil_px, look_px)

            np.savez_compressed(
                npz_path,
                img=crop_clean,
                oil_mask=oil_mask,
                look_mask=look_mask,
                valid=valid.astype(np.uint8),
                mt=np.asarray(mt_crop, dtype=np.float64),
            )
            rec = {
                "subset_id": sid,
                "product": prod,
                "split": split_name,
                "subset_type": entry["subset_type"],
                "status": "OK",
                "snap_s": round(snap_s, 1),
                "orig_shape": [h, w],
                "valid_frac": round(float(valid.mean()), 4),
                "oil_px": oil_px,
                "look_px": look_px,
                "label_tier": tier,
                "class_label": cls_label,
                "npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
                "bbox_crop": [round(lon0, 6), round(lat0, 6), round(lon1, 6), round(lat1, 6)],
            }
            records.append(rec)
            with manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"   -> OK {snap_s:.1f}s tier={tier} oil={oil_px} look={look_px} valid={rec['valid_frac']:.3f} npz={rec['npz_mb']}MB", flush=True)
        finally:
            for p in (tmp_tif, tmp_xml):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
    return records


def score_val_baseline() -> dict:
    out_dir = CACHE_DIR / "VAL"
    manifest_path = out_dir / "manifest.jsonl"
    assert manifest_path.is_file(), "VAL manifest missing; run --split VAL first"
    recs = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["status"] == "OK":
                recs[r["subset_id"]] = r

    s1 = load_s1("cpu")
    refs = load_s1_refs()
    clf = build_classifier("vh_vv")
    ck = torch.load(CLF_CKPT, map_location="cpu", weights_only=False)
    clf.load_state_dict(ck.get("model_state_dict", ck))
    clf.eval()

    rows = []
    s1_tp = s1_fp = s1_fn = s1_lfp = 0
    sg_tp = sg_fp = sg_fn = sg_lfp = 0
    total_oil = total_look = 0
    unlab_s1_px = unlab_sg_px = unlab_total_px = 0
    unlab_s1_blocks = unlab_sg_blocks = unlab_blocks = 0
    pure_y, pure_scores = [], []

    for sid, r in sorted(recs.items()):
        npz_path = out_dir / f"{sid}.npz"
        with np.load(npz_path, allow_pickle=False) as blob:
            img = np.asarray(blob["img"], dtype=np.float32)
            oil_m = np.asarray(blob["oil_mask"], dtype=bool)
            look_m = np.asarray(blob["look_mask"], dtype=bool)
            valid = np.asarray(blob["valid"], dtype=bool)

        img_c = np.clip(img, -50.0, 10.0)
        prep = prepare_segmenter_image(img_c, "s1", refs)
        s1_p = reconstruct_map(s1, prep, device="cpu", batch_size=8)
        cx = prepare_classifier_input(img_c, "vh_vv").unsqueeze(0)
        with torch.inference_mode():
            sp = clf(cx).softmax(dim=1)[0].cpu().numpy()
        sg_p = soft_gate(s1_p, sp)
        s1_b = (s1_p >= np.float32(THRESHOLD)) & valid
        sg_b = (sg_p >= np.float32(THRESHOLD)) & valid
        oil_v = oil_m & valid
        look_v = look_m & valid

        tp1, fp1, fn1, lfp1 = int((s1_b & oil_v).sum()), int((s1_b & ~oil_v).sum()), int((~s1_b & oil_v).sum()), int((s1_b & look_v).sum())
        tp2, fp2, fn2, lfp2 = int((sg_b & oil_v).sum()), int((sg_b & ~oil_v).sum()), int((~sg_b & oil_v).sum()), int((sg_b & look_v).sum())

        s1_tp += tp1; s1_fp += fp1; s1_fn += fn1; s1_lfp += lfp1
        sg_tp += tp2; sg_fp += fp2; sg_fn += fn2; sg_lfp += lfp2
        total_oil += int(oil_v.sum())
        total_look += int(look_v.sum())

        if r["label_tier"] == "unlabeled_water":
            unlab_blocks += 1
            unlab_total_px += int(valid.sum())
            unlab_s1_px += int(s1_b.sum())
            unlab_sg_px += int(sg_b.sum())
            unlab_s1_blocks += int(s1_b.any())
            unlab_sg_blocks += int(sg_b.any())
        elif r["label_tier"] == "pure_oil":
            pure_y.append(1)
            pure_scores.append(float(sp[1]))
        elif r["label_tier"] == "lookalike_only":
            pure_y.append(0)
            pure_scores.append(float(sp[1]))

        rows.append({
            "subset_id": sid, "product": r["product"], "label_tier": r["label_tier"],
            "oil_px": int(oil_v.sum()), "look_px": int(look_v.sum()), "valid_px": int(valid.sum()),
            "p_no_oil": round(float(sp[0]), 4), "p_oil": round(float(sp[1]), 4), "p_lookalike": round(float(sp[2]), 4),
            "s1_tp": tp1, "s1_fp": fp1, "s1_fn": fn1, "s1_look_fp": lfp1,
            "sg_tp": tp2, "sg_fp": fp2, "sg_fn": fn2, "sg_look_fp": lfp2,
        })
        print(f"VAL {sid:36s} tier={r['label_tier']:15s} p_oil={sp[1]:.4f} S1(TP={tp1},LFP={lfp1}) SG(TP={tp2},LFP={lfp2})", flush=True)

    pure_auroc = float(roc_auc_score(pure_y, pure_scores)) if len(set(pure_y)) == 2 else None
    s1_look_fpr = s1_lfp / max(total_look, 1)
    sg_look_fpr = sg_lfp / max(total_look, 1)
    summary = {
        "protocol": "gulfoilsar_retrain_split_2026-12-27_v2",
        "scope": "BASELINE on 2022 VAL (frozen S1 + frozen local VH/VV classifier, NO retraining)",
        "n_val_blocks": len(rows),
        "n_pure_oil_blocks": sum(1 for y in pure_y if y == 1),
        "n_lookalike_only_blocks": sum(1 for y in pure_y if y == 0),
        "n_mixed_blocks": sum(1 for r in rows if r["label_tier"] == "mixed_oil_look"),
        "n_unlabeled_blocks": unlab_blocks,
        "pure_oil_vs_lookalike_auroc": round(pure_auroc, 4) if pure_auroc is not None else None,
        "s1_alone": {
            "tp": s1_tp, "fp": s1_fp, "fn": s1_fn, "look_fp": s1_lfp,
            "recall": round(s1_tp / max(total_oil, 1), 4),
            "precision": round(s1_tp / max(s1_tp + s1_fp, 1), 4),
            "lookalike_pixel_fpr": round(s1_look_fpr, 4),
        },
        "soft_gate": {
            "tp": sg_tp, "fp": sg_fp, "fn": sg_fn, "look_fp": sg_lfp,
            "recall": round(sg_tp / max(total_oil, 1), 4),
            "precision": round(sg_tp / max(sg_tp + sg_fp, 1), 4),
            "lookalike_pixel_fpr": round(sg_look_fpr, 4),
            "fpr_ratio_vs_s1": round(sg_look_fpr / max(s1_look_fpr, 1e-9), 4),
        },
        "unlabeled_water_firing": {
            "n_blocks": unlab_blocks,
            "s1_firing_blocks": unlab_s1_blocks,
            "s1_firing_pixel_frac": round(unlab_s1_px / max(unlab_total_px, 1), 5),
            "sg_firing_blocks": unlab_sg_blocks,
            "sg_firing_pixel_frac": round(unlab_sg_px / max(unlab_total_px, 1), 5),
        },
        "rows": rows,
    }
    (PLAN_DIR / "val_baseline_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (PLAN_DIR / "val_baseline_v2.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nVAL BASELINE SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["VAL", "TRAIN"], default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--score-val-baseline", action="store_true")
    args = ap.parse_args()
    if args.split:
        build_split(args.split, limit=args.limit)
    if args.score_val_baseline:
        score_val_baseline()
    print("Free C: GB =", round(shutil.disk_usage("C:/").free / (1024 ** 3), 2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
