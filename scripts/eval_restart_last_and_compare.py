"""Post-run full-VAL scoring for restart S0/S1 checkpoint_last.pt and paired S1 vs S0 comparison.

PREPARE ONLY: does not run GPU unless explicitly invoked with --device cuda.
Uses the exact same evaluator, thresholds, and NPZ schema as B0's epoch_18_scenes.npz
(ml.evaluation.real_s1_val.scene_record / table_from_records / save_table / summarize).

Usage (after cooling is confirmed and S0, S1 have finished):
  python scripts/eval_restart_last_and_compare.py score --exp-dir experiments/real_s1/restart_S0_control_seed42 --device cuda
  python scripts/eval_restart_last_and_compare.py score --exp-dir experiments/real_s1/restart_S1_scenenorm_seed42 --device cuda --scene-norm-cache reports/restart_plan_2026-12/scene_norm_medians_train_val.json
  python scripts/eval_restart_last_and_compare.py compare --s0 experiments/real_s1/restart_S0_control_seed42/val/last_scenes.npz --s1 experiments/real_s1/restart_S1_scenenorm_seed42/val/last_scenes.npz --b0 experiments/real_s1/b0_real_s1_unet_seed42/val/epoch_18_scenes.npz --out reports/restart_plan_2026-12/s1_vs_s0_compare.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real.dataset import load_npz_member, normalize_raster  # noqa: E402
from ml.data.real.scene_norm import load_median_cache, normalize_crop, normalize_scene  # noqa: E402
from ml.evaluation import real_s1_val  # noqa: E402
from ml.models.registry import build_model  # noqa: E402

MANIFEST = ROOT / "data/manifests/REAL_S1_V2.csv"
SPLIT = ROOT / "data/splits/real_s1_v2_split.json"
LOCKED = "13761290"
TILE = 256
CC_MIN_AREA = 100
CC_THRESHOLDS = (0.3, 0.5, 0.65, 0.8, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999)
AREA_CAP = 0.10
N_BOOT = 2000
BOOT_SEED = 42


def _gpu_temp() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:  # noqa: BLE001
        return None


def _thermal_check(pause_c: float, resume_c: float, hard_stop_c: float) -> None:
    t = _gpu_temp()
    if t is None:
        return
    if t >= hard_stop_c:
        raise RuntimeError(f"THERMAL HARD STOP: {t}C >= {hard_stop_c}C")
    if t >= pause_c:
        t0 = time.monotonic()
        while True:
            time.sleep(5)
            t = _gpu_temp()
            if t is None or t <= resume_c:
                return
            if t >= hard_stop_c:
                raise RuntimeError(f"THERMAL HARD STOP during cooldown: {t}C")
            if time.monotonic() - t0 > 300:
                raise RuntimeError(f"THERMAL cooldown timeout at {t}C")


def _load_val_rows(max_scenes: int = 0) -> List[dict]:
    data = Path(os.environ.get("MARINEX_DATA_ROOT") or (Path.home() / "marinex_data"))
    cache_dir = data / "processed" / "sentinel1" / "cache"
    split_obj = json.loads(SPLIT.read_text(encoding="utf-8"))
    val_ids = set(split_obj["splits"]["val"])
    rows = []
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            sid = r["sample_id"]
            if sid not in val_ids:
                continue
            if LOCKED in sid or LOCKED in r.get("source_doi", ""):
                raise RuntimeError(f"Locked Part III ID encountered: {sid}")
            if str(r.get("v2_active", "")).lower() not in ("true", "1", "yes"):
                continue
            r = dict(r)
            r["cache_npz"] = str(cache_dir / (sid + ".npz"))
            rows.append(r)
    rows.sort(key=lambda x: x["sample_id"])
    if max_scenes > 0:
        rows = rows[:max_scenes]
    else:
        assert len(rows) == 386, f"Expected 386 VAL scenes, got {len(rows)}"
    return rows


def _predict_full_scene(model: torch.nn.Module, img_norm: np.ndarray, device: torch.device, batch_tiles: int) -> np.ndarray:
    h, w, _ = img_norm.shape
    probs = np.empty((h, w), dtype=np.float32)
    coords = [(y, x) for y in range(0, h, TILE) for x in range(0, w, TILE)]
    with torch.no_grad():
        for i in range(0, len(coords), batch_tiles):
            bc = coords[i : i + batch_tiles]
            batch = np.stack([img_norm[y : y + TILE, x : x + TILE].transpose(2, 0, 1) for y, x in bc], axis=0)
            out = torch.sigmoid(model(torch.from_numpy(batch).to(device=device, dtype=torch.float32))).squeeze(1).cpu().numpy()
            for (y, x), tp in zip(bc, out):
                probs[y : y + TILE, x : x + TILE] = tp
    return probs


def _cc_summary(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cnt = np.zeros(len(CC_THRESHOLDS), dtype=np.int32)
    mx = np.zeros(len(CC_THRESHOLDS), dtype=np.int64)
    for ti, thr in enumerate(CC_THRESHOLDS):
        labeled, n = ndimage.label(probs >= np.float32(thr))
        if n == 0:
            continue
        sizes = np.bincount(labeled.ravel())[1:]
        keep = sizes[sizes >= CC_MIN_AREA]
        if keep.size:
            cnt[ti] = int(keep.size)
            mx[ti] = int(keep.max())
    return cnt, mx


def cmd_score(args: argparse.Namespace) -> int:
    exp_dir = Path(args.exp_dir)
    val_dir = Path(args.out_dir) if args.out_dir else (exp_dir / "val")
    val_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=32).to(device)
    epoch_label = -1
    if args.dummy_checkpoint:
        epoch_label = 0
        ckpt_used = "DUMMY_UNINITIALIZED"
    else:
        ckpt_path = Path(args.checkpoint) if args.checkpoint else (exp_dir / "checkpoints" / "checkpoint_last.pt")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        epoch_label = int(ck.get("epoch", -1))
        ckpt_used = str(ckpt_path)
    model.eval()

    # Auto-detect scene_norm_ref.json inside exp_dir (S1 uses median, S0 does not).
    ref_path = exp_dir / "scene_norm_ref.json"
    scene_norm_ref = None
    scene_norm_cache = None
    if ref_path.exists() and not args.disable_scene_norm:
        saved = json.loads(ref_path.read_text(encoding="utf-8"))
        scene_norm_ref = (float(saved["ref_ch0"]), float(saved["ref_ch1"]))
        if args.scene_norm_cache:
            scene_norm_cache = load_median_cache(args.scene_norm_cache)

    rows = _load_val_rows(max_scenes=args.max_scenes)
    records = []
    cc_counts = []
    cc_max_areas = []
    t0 = time.monotonic()
    for i, r in enumerate(rows, 1):
        if device.type == "cuda":
            _thermal_check(args.thermal_pause_c, args.thermal_resume_c, args.thermal_emergency_c)
        img_raw = load_npz_member(r["cache_npz"], "img.npy", dtype=np.float32)
        mask = load_npz_member(r["cache_npz"], "mask.npy", dtype=np.uint8)
        if scene_norm_ref is not None:
            sid = r["sample_id"]
            if scene_norm_cache is not None and sid in scene_norm_cache:
                e = scene_norm_cache[sid]
                img_norm = normalize_crop(img_raw, (float(e["scene_median_ch0"]), float(e["scene_median_ch1"])), scene_norm_ref)
            else:
                img_norm, _, _ = normalize_scene(img_raw, scene_norm_ref)
        else:
            img_norm = normalize_raster(img_raw)
        probs = _predict_full_scene(model, img_norm, device, args.batch_tiles)
        records.append(real_s1_val.scene_record(r["sample_id"], r["class"], probs, mask))
        cnt, mx = _cc_summary(probs)
        cc_counts.append(cnt)
        cc_max_areas.append(mx)
        if args.eval_cooldown_ms > 0 and device.type == "cuda":
            time.sleep(args.eval_cooldown_ms / 1000.0)
        if i % 20 == 0 or i == len(rows):
            print(f"[score] {i}/{len(rows)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    table = real_s1_val.table_from_records(records)
    out_npz = val_dir / args.out_name
    real_s1_val.save_table(table, out_npz)

    # Companion CC extras (aligned to sorted sample_id order inside table)
    order = np.argsort([r["sample_id"] for r in records])
    extras_path = val_dir / (Path(args.out_name).stem.replace("_scenes", "") + "_cc_extras.npz")
    np.savez_compressed(
        extras_path,
        sample_id=table["sample_id"],
        klass=table["klass"],
        cc_thresholds=np.array(CC_THRESHOLDS, dtype=np.float64),
        cc_min_area=np.array(CC_MIN_AREA, dtype=np.int64),
        cc_count=np.stack(cc_counts, axis=0)[order],
        cc_max_area=np.stack(cc_max_areas, axis=0)[order],
    )

    if len(rows) >= 10:
        summ = real_s1_val.summarize(table, n_boot=args.n_boot_summary, seed=BOOT_SEED)
    else:
        summ = {"n_scenes": len(rows), "note": "smoke test (<10 scenes); bootstrap skipped"}
    summ.update({
        "epoch": epoch_label,
        "checkpoint": ckpt_used,
        "scene_norm": "median" if scene_norm_ref is not None else "off",
        "scene_norm_ref": list(scene_norm_ref) if scene_norm_ref is not None else None,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "protocol": real_s1_val.PROTOCOL_VERSION,
        "out_npz": str(out_npz),
        "cc_extras_npz": str(extras_path),
    })
    summ_path = val_dir / (Path(args.out_name).stem.replace("_scenes", "") + "_summary.json")
    summ_path.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"[score] saved {out_npz}, {extras_path}, {summ_path}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
def _auroc(scores: np.ndarray, pos: np.ndarray) -> float:
    p = scores[pos]
    n = scores[~pos]
    if p.size == 0 or n.size == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    ss = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    return float((ranks[pos].sum() - p.size * (p.size + 1) / 2) / (p.size * n.size))


def _load_extras_near(npz_path: Path, sample_ids: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    cand = npz_path.with_name(npz_path.stem.replace("_scenes", "") + "_cc_extras.npz")
    if not cand.exists():
        return None
    with np.load(cand, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if not np.array_equal(d["sample_id"], sample_ids):
        return None
    return d


def _apply_cap(counts: np.ndarray, n_pixels: np.ndarray, ti: int, cap: Optional[float]) -> np.ndarray:
    """Return (N, 4) counts at threshold index ti with optional area cap zeroing TP/FP."""
    c = counts[:, ti, :].astype(np.float64, copy=True)
    if cap is None:
        return c
    pred_frac = (c[:, 0] + c[:, 1]) / np.maximum(n_pixels.astype(np.float64), 1.0)
    rej = pred_frac > cap
    if np.any(rej):
        c[rej, 3] += c[rej, 1]  # FP -> TN
        c[rej, 2] += c[rej, 0]  # TP -> FN
        c[rej, 0] = 0.0
        c[rej, 1] = 0.0
    return c


def _pick_thr_for_recall(tbl: dict, target_recall: float, cap: Optional[float], w: Optional[np.ndarray] = None) -> Tuple[int, float]:
    klass = tbl["klass"]
    oil_m = klass == "oil"
    thrs = tbl["thresholds"]
    best_ti = len(thrs) - 1
    best_gap = float("inf")
    reached = False
    for ti in range(len(thrs)):
        c = _apply_cap(tbl["counts"], tbl["n_pixels"], ti, cap)
        if w is not None:
            oc = (c[oil_m] * w[oil_m, None]).sum(axis=0)
        else:
            oc = c[oil_m].sum(axis=0)
        rec = oc[0] / max(oc[0] + oc[2], 1e-12)
        if rec >= target_recall:
            gap = rec - target_recall
            if not reached or gap < best_gap:
                reached = True
                best_gap = gap
                best_ti = ti
        elif not reached:
            gap = target_recall - rec
            if gap < best_gap:
                best_gap = gap
                best_ti = ti
    return best_ti, float(thrs[best_ti])


def _best_f1_thr(tbl: dict, cap: Optional[float], w: Optional[np.ndarray] = None) -> Tuple[int, float]:
    best_ti, best_f1 = 0, -1.0
    for ti in range(len(tbl["thresholds"])):
        c = _apply_cap(tbl["counts"], tbl["n_pixels"], ti, cap)
        gc = (c * w[:, None]).sum(axis=0) if w is not None else c.sum(axis=0)
        f1 = (2 * gc[0]) / max(2 * gc[0] + gc[1] + gc[2], 1e-12)
        if f1 > best_f1:
            best_f1 = f1
            best_ti = ti
    return best_ti, float(tbl["thresholds"][best_ti])


def _compute_metrics(tbl: dict, extras: Optional[dict], cap: Optional[float], w: Optional[np.ndarray] = None,
                     fixed_t40: Optional[int] = None, fixed_t50: Optional[int] = None, fixed_tf1: Optional[int] = None) -> dict:
    klass = tbl["klass"]
    oil_m = klass == "oil"
    la_m = klass == "lookalike"
    no_m = klass == "no_oil"
    gt_frac = tbl["gt_pixels"] / np.maximum(tbl["n_pixels"].astype(np.float64), 1.0)
    big_oil_m = oil_m & (gt_frac > AREA_CAP)
    wt = (lambda mask: w[mask, None] if w is not None else 1.0)

    def m1_at(target_rec: float, fixed_ti: Optional[int]):
        ti, thr = (fixed_ti, float(tbl["thresholds"][fixed_ti])) if fixed_ti is not None else _pick_thr_for_recall(tbl, target_rec, cap, w)
        c = _apply_cap(tbl["counts"], tbl["n_pixels"], ti, cap)
        gc = (c * (w[:, None] if w is not None else 1.0)).sum(axis=0)
        oc = (c[oil_m] * wt(oil_m)).sum(axis=0)
        lc = (c[la_m] * wt(la_m)).sum(axis=0)
        nc = (c[no_m] * wt(no_m)).sum(axis=0)
        la_fp_per = c[la_m, 1]
        if w is not None:
            # weighted top-10 worst lookalike scenes by FP
            eff_fp = la_fp_per * w[la_m]
        else:
            eff_fp = la_fp_per
        top10 = float(np.sort(eff_fp)[-10:].sum() / max(eff_fp.sum(), 1e-12)) if eff_fp.size else 0.0
        # M5: fraction of lookalike/no_oil scenes with >=100px component at nearest CC threshold
        m5_la = m5_no = None
        if extras is not None:
            cti = int(np.argmin(np.abs(extras["cc_thresholds"] - thr)))
            has_c = extras["cc_count"][:, cti] > 0
            if w is not None:
                m5_la = float((has_c[la_m] * w[la_m]).sum() / max(w[la_m].sum(), 1e-12))
                m5_no = float((has_c[no_m] * w[no_m]).sum() / max(w[no_m].sum(), 1e-12))
            else:
                m5_la = float(has_c[la_m].mean()) if la_m.any() else 0.0
                m5_no = float(has_c[no_m].mean()) if no_m.any() else 0.0
        # M6: recall on oil scenes whose true mask fraction exceeds AREA_CAP
        m6_rec = None
        if big_oil_m.any():
            bc = (c[big_oil_m] * wt(big_oil_m)).sum(axis=0)
            m6_rec = float(bc[0] / max(bc[0] + bc[2], 1e-12))
        return {
            "ti": ti,
            "threshold": thr,
            "global_precision": float(gc[0] / max(gc[0] + gc[1], 1e-12)),
            "oil_recall": float(oc[0] / max(oc[0] + oc[2], 1e-12)),
            "la_fpr": float(lc[1] / max(lc[1] + lc[3], 1e-12)),
            "no_fpr": float(nc[1] / max(nc[1] + nc[3], 1e-12)),
            "m3_top10_la_fp_share": top10,
            "m5_la_scene_flag_100px": m5_la,
            "m5_no_scene_flag_100px": m5_no,
            "m6_big_oil_recall": m6_rec,
            "m6_big_oil_count": int(big_oil_m.sum()),
        }

    m1_40 = m1_at(0.40, fixed_t40)
    m1_50 = m1_at(0.50, fixed_t50)

    ti_f1, thr_f1 = (fixed_tf1, float(tbl["thresholds"][fixed_tf1])) if fixed_tf1 is not None else _best_f1_thr(tbl, cap, w)
    cf = _apply_cap(tbl["counts"], tbl["n_pixels"], ti_f1, cap)
    ocf = (cf[oil_m] * wt(oil_m)).sum(axis=0)
    m2 = {
        "ti": ti_f1,
        "threshold": thr_f1,
        "oil_dice": float((2 * ocf[0]) / max(2 * ocf[0] + ocf[1] + ocf[2], 1e-12)),
        "oil_iou": float(ocf[0] / max(ocf[0] + ocf[1] + ocf[2], 1e-12)),
        "oil_precision": float(ocf[0] / max(ocf[0] + ocf[1], 1e-12)),
        "oil_recall": float(ocf[0] / max(ocf[0] + ocf[2], 1e-12)),
    }

    # M4: scene-level AUROC at 0.95 (flagged fraction and largest component area)
    ti_95 = int(np.argmin(np.abs(tbl["thresholds"] - 0.95)))
    c95 = _apply_cap(tbl["counts"], tbl["n_pixels"], ti_95, cap)
    flagged_frac = (c95[:, 0] + c95[:, 1]) / np.maximum(tbl["n_pixels"].astype(np.float64), 1.0)
    m4_la = _auroc(flagged_frac[oil_m | la_m], oil_m[oil_m | la_m]) if w is None else None
    m4_no = _auroc(flagged_frac[oil_m | no_m], oil_m[oil_m | no_m]) if w is None else None
    m4_cc_la = m4_cc_no = None
    if extras is not None and w is None:
        cti95 = int(np.argmin(np.abs(extras["cc_thresholds"] - 0.95)))
        max_area = extras["cc_max_area"][:, cti95].astype(np.float64)
        m4_cc_la = _auroc(max_area[oil_m | la_m], oil_m[oil_m | la_m])
        m4_cc_no = _auroc(max_area[oil_m | no_m], oil_m[oil_m | no_m])
    return {
        "m1_r40": m1_40,
        "m1_r50": m1_50,
        "m2": m2,
        "m4": {
            "flagged_frac_thr": float(tbl["thresholds"][ti_95]),
            "auroc_oil_vs_la_flagged": m4_la,
            "auroc_oil_vs_no_flagged": m4_no,
            "auroc_oil_vs_la_max_cc": m4_cc_la,
            "auroc_oil_vs_no_max_cc": m4_cc_no,
        },
    }


def _paired_bootstrap(tbl_a: dict, tbl_b: dict, cap: Optional[float], n_boot: int, seed: int) -> dict:
    """Paired stratified scene bootstrap for (A - B), i.e., (S1 - S0)."""
    assert np.array_equal(tbl_a["sample_id"], tbl_b["sample_id"]), "S0/S1 sample_id mismatch"
    klass = tbl_a["klass"]
    n = len(klass)
    rng = np.random.RandomState(seed)
    cls_idx = {k: np.where(klass == k)[0] for k in ("oil", "lookalike", "no_oil") if (klass == k).any()}

    # Point estimates
    pa = _compute_metrics(tbl_a, None, cap)
    pb = _compute_metrics(tbl_b, None, cap)

    ti95_a = int(np.argmin(np.abs(tbl_a["thresholds"] - 0.95)))
    ti95_b = int(np.argmin(np.abs(tbl_b["thresholds"] - 0.95)))
    ff_a = ((_apply_cap(tbl_a["counts"], tbl_a["n_pixels"], ti95_a, cap)[:, :2]).sum(axis=1)) / np.maximum(tbl_a["n_pixels"], 1.0)
    ff_b = ((_apply_cap(tbl_b["counts"], tbl_b["n_pixels"], ti95_b, cap)[:, :2]).sum(axis=1)) / np.maximum(tbl_b["n_pixels"], 1.0)

    diffs = {"d_m1_r40_prec": [], "d_m1_r40_rec": [], "d_m2_oil_dice": [], "d_m4_auroc_la": []}
    for _ in range(n_boot):
        idx_parts = []
        w = np.zeros(n, dtype=np.float64)
        for idxs in cls_idx.values():
            pick = rng.choice(idxs, size=len(idxs), replace=True)
            idx_parts.append(pick)
            for j in pick:
                w[j] += 1.0
        idx_all = np.concatenate(idx_parts)
        ma = _compute_metrics(tbl_a, None, cap, w=w)
        mb = _compute_metrics(tbl_b, None, cap, w=w)
        diffs["d_m1_r40_prec"].append(ma["m1_r40"]["global_precision"] - mb["m1_r40"]["global_precision"])
        diffs["d_m1_r40_rec"].append(ma["m1_r40"]["oil_recall"] - mb["m1_r40"]["oil_recall"])
        diffs["d_m2_oil_dice"].append(ma["m2"]["oil_dice"] - mb["m2"]["oil_dice"])
        kl_s = klass[idx_all]
        om_la = (kl_s == "oil") | (kl_s == "lookalike")
        if (kl_s == "oil").any() and (kl_s == "lookalike").any():
            aa = _auroc(ff_a[idx_all][om_la], kl_s[om_la] == "oil")
            ab = _auroc(ff_b[idx_all][om_la], kl_s[om_la] == "oil")
            diffs["d_m4_auroc_la"].append(aa - ab)

    out = {}
    for k, vals in diffs.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "point": None if len(arr) == 0 else float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) else None,
        }
    out["d_m1_r40_prec"]["point"] = pa["m1_r40"]["global_precision"] - pb["m1_r40"]["global_precision"]
    out["d_m1_r40_rec"]["point"] = pa["m1_r40"]["oil_recall"] - pb["m1_r40"]["oil_recall"]
    out["d_m2_oil_dice"]["point"] = pa["m2"]["oil_dice"] - pb["m2"]["oil_dice"]
    out["d_m4_auroc_la"]["point"] = pa["m4"]["auroc_oil_vs_la_flagged"] - pb["m4"]["auroc_oil_vs_la_flagged"]
    return out


def _decision(raw_diff: dict, cap_diff: dict, s1_raw: dict, s1_cap: dict) -> str:
    if (
        raw_diff["d_m1_r40_prec"]["ci95"] is None
        or raw_diff["d_m2_oil_dice"]["ci95"] is None
        or raw_diff["d_m4_auroc_la"]["ci95"] is None
        or cap_diff["d_m1_r40_prec"]["ci95"] is None
    ):
        return "INSUFFICIENT_CLASSES"
    r_p_lo, r_p_hi = raw_diff["d_m1_r40_prec"]["ci95"]
    r_d_hi = raw_diff["d_m2_oil_dice"]["ci95"][1]
    r_a_lo = raw_diff["d_m4_auroc_la"]["ci95"][0]
    c_p_lo, c_p_hi = cap_diff["d_m1_r40_prec"]["ci95"]
    if r_p_hi < 0 or r_d_hi < 0:
        return "REGRESSED"
    if r_p_lo > 0 and (c_p_lo <= 0 or s1_raw["m4"]["auroc_oil_vs_la_flagged"] <= 0.5):
        return "SHORTCUT-SUSPECT"
    if r_p_lo > 0 and r_a_lo > 0 and raw_diff["d_m1_r40_rec"]["point"] >= 0:
        return "IMPROVED"
    if r_p_lo <= 0 <= r_p_hi:
        return "NO CHANGE"
    return "SHORTCUT-SUSPECT" if s1_cap["m4"]["auroc_oil_vs_la_flagged"] <= 0.5 else "NO CHANGE"


def cmd_compare(args: argparse.Namespace) -> int:
    s0_p, s1_p = Path(args.s0), Path(args.s1)
    s0 = real_s1_val.load_table(s0_p)
    s1 = real_s1_val.load_table(s1_p)
    s0_ex = _load_extras_near(s0_p, s0["sample_id"])
    s1_ex = _load_extras_near(s1_p, s1["sample_id"])

    payload: dict = {
        "primary_comparison": "S1_last vs S0_last (paired stratified scene bootstrap; B0-ep18 reference only)",
        "area_cap": AREA_CAP,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "models": {},
    }
    for name, tbl, ex in (("S0_last", s0, s0_ex), ("S1_last", s1, s1_ex)):
        payload["models"][name] = {
            "raw": _compute_metrics(tbl, ex, None),
            "cap_0p10": _compute_metrics(tbl, ex, AREA_CAP),
        }
    if args.b0 and Path(args.b0).exists():
        b0 = real_s1_val.load_table(Path(args.b0))
        payload["models"]["B0_ep18_ref"] = {
            "raw": _compute_metrics(b0, None, None),
            "cap_0p10": _compute_metrics(b0, None, AREA_CAP),
        }

    raw_diff = _paired_bootstrap(s1, s0, None, args.n_boot, args.seed)
    cap_diff = _paired_bootstrap(s1, s0, AREA_CAP, args.n_boot, args.seed)
    label = _decision(raw_diff, cap_diff, payload["models"]["S1_last"]["raw"], payload["models"]["S1_last"]["cap_0p10"])
    payload["paired_S1_minus_S0"] = {"raw": raw_diff, "cap_0p10": cap_diff}
    payload["decision_label"] = label

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[compare] decision={label} saved {out_path}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("score")
    ps.add_argument("--exp-dir", required=True)
    ps.add_argument("--checkpoint", default="")
    ps.add_argument("--out-dir", default="")
    ps.add_argument("--out-name", default="last_scenes.npz")
    ps.add_argument("--scene-norm-cache", default="")
    ps.add_argument("--disable-scene-norm", action="store_true")
    ps.add_argument("--device", default="cuda")
    ps.add_argument("--batch-tiles", type=int, default=8)
    ps.add_argument("--max-scenes", type=int, default=0)
    ps.add_argument("--n-boot-summary", type=int, default=1000)
    ps.add_argument("--eval-cooldown-ms", type=int, default=200)
    ps.add_argument("--thermal-pause-c", type=float, default=84.0)
    ps.add_argument("--thermal-resume-c", type=float, default=78.0)
    ps.add_argument("--thermal-emergency-c", type=float, default=90.0)
    ps.add_argument("--dummy-checkpoint", action="store_true")

    pc = sub.add_parser("compare")
    pc.add_argument("--s0", required=True)
    pc.add_argument("--s1", required=True)
    pc.add_argument("--b0", default="")
    pc.add_argument("--out", required=True)
    pc.add_argument("--n-boot", type=int, default=N_BOOT)
    pc.add_argument("--seed", type=int, default=BOOT_SEED)

    args = ap.parse_args()
    return cmd_score(args) if args.cmd == "score" else cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
