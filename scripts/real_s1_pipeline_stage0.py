#!/usr/bin/env python3
"""Stage 0 — REAL_S1_V2 pipeline verification (read-only on frozen manifest/split).

Subcommands:
  audit-zeros       -> all_zero_scene_audit.csv
  audit-normalization -> normalization_audit.csv + dataset_source_confounds.md snippet
  audit-augmentation  -> overlay PNGs under reports/...
  b0-recover        -> b0_full_validation_report + prob maps + PR/FP plots
  tiny-overfit      -> diagnostic overfit gate (TRAIN-only, 20 scenes)

Does not modify V2 manifest/split or historical B0 checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_ROOT = ROOT / "reports" / "real_s1" / "precision_recovery"
B0_EXP = ROOT / "experiments" / "real_s1" / "b0_real_s1_unet_seed42"
MANIFEST_V2 = ROOT / "data" / "manifests" / "REAL_S1_V2.csv"
SPLIT_V2 = ROOT / "data" / "splits" / "real_s1_v2_split.json"


def _load_trainer():
    spec = importlib.util.spec_from_file_location("real_s1_train", ROOT / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        )
    except Exception:
        return "unknown"


def _yaml_load_config(exp_dir: Path) -> dict:
    import yaml

    p = exp_dir / "config.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _split_map(split_json: Path) -> Dict[str, str]:
    data = json.loads(split_json.read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    for name, ids in data["splits"].items():
        sn = name.upper() if name != "locked_test" else "LOCKED_TEST"
        for sid in ids:
            out[sid] = sn
    return out


def _manifest_by_id(csv_path: Path) -> Dict[str, dict]:
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        return {row["sample_id"]: row for row in csv.DictReader(fh)}


def _interp_threshold_metric(by_threshold: List[dict], *, target_recall: float = None,
                             target_precision: float = None) -> Dict[str, Any]:
    """From summarize() by_threshold list (global metrics)."""
    out: Dict[str, Any] = {}
    if target_recall is not None:
        best = None
        for row in by_threshold:
            g = row["global"]
            rec = g["recall"]
            if rec is None:
                continue
            if rec >= target_recall:
                cand = (g["precision"], row["threshold"])
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            out[f"precision_at_recall_{target_recall:.2f}"] = {
                "precision": best[0], "threshold": best[1], "achievable": True
            }
        else:
            out[f"precision_at_recall_{target_recall:.2f}"] = {"achievable": False}
    if target_precision is not None:
        best = None
        for row in by_threshold:
            g = row["global"]
            prec = g["precision"]
            if prec is None:
                continue
            if prec >= target_precision:
                cand = (g["recall"], row["threshold"])
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            out[f"recall_at_precision_{target_precision:.2f}"] = {
                "recall": best[0], "threshold": best[1], "achievable": True
            }
        else:
            out[f"recall_at_precision_{target_precision:.2f}"] = {"achievable": False}
    return out


def _read_cache_index() -> Dict[str, dict]:
    from ml.data.real.dataset import default_cache_dir

    cache_dir = default_cache_dir()
    index_path = cache_dir.parent / "cache_index.csv"
    out: Dict[str, dict] = {}
    if not index_path.is_file():
        return out
    with open(index_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = row.get("sample_id")
            if sid:
                out[sid] = row
    return out


def cmd_audit_zeros(_args) -> int:
    from ml.data.real.dataset import default_cache_dir, load_npz_member

    out_csv = OUT_ROOT / "all_zero_scene_audit.csv"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    m = _manifest_by_id(MANIFEST_V2)
    sm = _split_map(SPLIT_V2)
    cache_dir = default_cache_dir()
    index = _read_cache_index()
    fields = [
        "sample_id", "source_record", "archive", "v2_split", "klass", "split",
        "manifest_val_min", "manifest_val_max", "manifest_val_mean",
        "vv_min", "vv_max", "vv_mean", "vv_std", "vh_min", "vh_max", "vh_mean", "vh_std",
        "finite_pixels", "non_finite_pixels", "mask_positive_pixels",
        "raw_tiff_listed", "category",
    ]
    rows_out: List[dict] = []
    for sid, meta in sorted(m.items()):
        if meta.get("v2_active", "").lower() != "true":
            continue
        if sm.get(sid) == "LOCKED_TEST":
            continue
        npz = cache_dir / (sid + ".npz")
        cat = "not_cached"
        rec = {k: "" for k in fields}
        rec.update({
            "sample_id": sid,
            "source_record": meta.get("source_record", ""),
            "archive": meta.get("archive", ""),
            "v2_split": meta.get("v2_split", ""),
            "klass": meta.get("class", ""),
            "split": sm.get(sid, ""),
            "manifest_val_min": meta.get("val_min", ""),
            "manifest_val_max": meta.get("val_max", ""),
            "manifest_val_mean": meta.get("val_mean", ""),
            "mask_positive_pixels": meta.get("positive_pixels", ""),
            "raw_tiff_listed": str(bool(meta.get("image_abs_path"))),
        })
        idx_row = index.get(sid, {})
        idx_max = idx_row.get("val_max", "")
        need_decode = (
            npz.is_file()
            and (
                idx_max in ("", None)
                or (str(idx_max).replace(".", "", 1).isdigit() and float(idx_max) == 0.0)
                or meta.get("val_max") in ("0", "0.0", 0)
            )
        )
        if not npz.is_file():
            rec["category"] = "missing_npz"
            rows_out.append(rec)
            continue
        if not need_decode:
            try:
                rec["vv_max"] = float(idx_row.get("val_max", meta.get("val_max", "nan")))
                rec["vv_min"] = float(idx_row.get("val_min", meta.get("val_min", "nan")))
                rec["vv_mean"] = float(idx_row.get("val_mean", meta.get("val_mean", "nan")))
            except (TypeError, ValueError):
                rec["vv_max"] = rec["vv_min"] = rec["vv_mean"] = ""
            rec["mask_positive_pixels"] = meta.get("positive_pixels", "")
            rec["category"] = "ok_dynamic_range_index_only"
            rows_out.append(rec)
            continue
        try:
            img = load_npz_member(npz, "img.npy", dtype=np.float32)
            mask = load_npz_member(npz, "mask.npy", dtype=np.uint8)
        except Exception as exc:
            rec["category"] = f"load_error:{type(exc).__name__}"
            rows_out.append(rec)
            continue
        c0, c1 = img[..., 0], img[..., 1]
        finite = np.isfinite(c0) & np.isfinite(c1)
        rec["finite_pixels"] = int(finite.sum())
        rec["non_finite_pixels"] = int((~finite).sum())
        rec["mask_positive_pixels"] = int((mask > 0).sum())
        for prefix, ch in (("vv", c0), ("vh", c1)):
            rec[f"{prefix}_min"] = float(np.nanmin(ch))
            rec[f"{prefix}_max"] = float(np.nanmax(ch))
            rec[f"{prefix}_mean"] = float(np.nanmean(ch))
            rec[f"{prefix}_std"] = float(np.nanstd(ch))
        if rec["vv_max"] == 0 and rec["vh_max"] == 0:
            if rec["vv_min"] == 0 and rec["vh_min"] == 0:
                if rec["non_finite_pixels"] > 0:
                    cat = "non_finite_fill"
                elif rec["finite_pixels"] == 0:
                    cat = "empty_array"
                else:
                    cat = "all_zero_both_channels"
            else:
                cat = "zero_max_only"
        else:
            cat = "ok_dynamic_range_decoded"
        rec["category"] = cat
        rows_out.append(rec)

    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    zero_n = sum(1 for r in rows_out if r["category"] == "all_zero_both_channels")
    print("wrote %s (%d scenes, %d all_zero_both_channels)" % (out_csv, len(rows_out), zero_n))
    return 0


def cmd_audit_normalization(_args) -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    m = _manifest_by_id(MANIFEST_V2)
    sm = _split_map(SPLIT_V2)
    rows_csv: List[dict] = []
    by_src_cls: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for sid, meta in m.items():
        if meta.get("v2_active", "").lower() != "true":
            continue
        sp = sm.get(sid, "")
        if sp == "LOCKED_TEST":
            continue
        try:
            vmin = float(meta["val_min"]) if meta.get("val_min") not in ("", None) else math.nan
            vmax = float(meta["val_max"]) if meta.get("val_max") not in ("", None) else math.nan
            vmean = float(meta["val_mean"]) if meta.get("val_mean") not in ("", None) else math.nan
        except (TypeError, ValueError):
            vmin = vmax = vmean = math.nan
        rec = {
            "sample_id": sid,
            "source_record": meta.get("source_record", ""),
            "archive": meta.get("archive", ""),
            "klass": meta.get("class", ""),
            "split": sp,
            "manifest_val_min": vmin,
            "manifest_val_max": vmax,
            "manifest_val_mean": vmean,
            "positive_pixels": meta.get("positive_pixels", ""),
            "dtype": meta.get("dtype", ""),
            "training_clip": "[-50,10]",
            "preprocessing_note": "per-tile clip in RealS1Dataset._to_tensors; Sigma0 dB in manifest stats",
        }
        rows_csv.append(rec)
        by_src_cls[(rec["source_record"], rec["klass"])].append(rec)

    norm_csv = OUT_ROOT / "normalization_audit.csv"
    with open(norm_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    lines = [
        "# Dataset source confounds (Stage 0 audit)\n",
        "Generated from REAL_S1_V2 manifest statistics (no LOCKED_TEST).\n",
        "Training applies **clip(-50, 10)** per tile (`ml/data/real/dataset.py:normalize_raster`).\n",
        "\n## Records by Zenodo source_record × class\n",
    ]
    for (src, klass), grp in sorted(by_src_cls.items()):
        mins = [g["manifest_val_min"] for g in grp if np.isfinite(g["manifest_val_min"])]
        maxs = [g["manifest_val_max"] for g in grp if np.isfinite(g["manifest_val_max"])]
        means = [g["manifest_val_mean"] for g in grp if np.isfinite(g["manifest_val_mean"])]
        splits = Counter(g["split"] for g in grp)
        lines.append(
            f"- **{src} / {klass}** n={len(grp)} splits={dict(splits)} "
            f"val_min p5={np.percentile(mins,5):.2f} med={np.median(mins):.2f} | "
            f"val_max p95={np.percentile(maxs,95):.2f} | val_mean med={np.median(means):.2f}\n"
        )
    lines.append(
        "\n**Confound warning:** `source_record` aligns with class for Part I/II archives "
        "(oil vs no_oil/lookalike). Part III (LOCKED_TEST) is sealed and excluded here. "
        "High class recall with poor look-alike FPR is consistent with archive/signature "
        "confounds, not proven causal oil physics.\n"
    )
    (OUT_ROOT / "dataset_source_confounds.md").write_text("".join(lines), encoding="utf-8")
    print("wrote %s and %s" % (norm_csv, OUT_ROOT / "dataset_source_confounds.md"))
    return 0


def cmd_audit_augmentation(args) -> int:
    import matplotlib.pyplot as plt
    from ml.data.real.dataset import RealS1Dataset, available_rows, default_cache_dir

    out_dir = OUT_ROOT / "augmentation_alignment"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = available_rows(MANIFEST_V2, split_json=SPLIT_V2, strict=True)
    sm = _split_map(SPLIT_V2)
    train_rows = [r for r in rows if sm.get(r.sample_id) == "TRAIN"]
    pick = _pick_tiny_subset(train_rows, sm, n=max(3, args.n_scenes))
    cdir = default_cache_dir()
    ds = RealS1Dataset(pick, ["TRAIN"], tile=256, split_map=sm, augment=True, seed=42, cache_dir=cdir)
    ds_noaug = RealS1Dataset(pick, ["TRAIN"], tile=256, split_map=sm, augment=False, seed=42, cache_dir=cdir)
    for idx, item in enumerate(ds.items):
        img0, mask0, _ = ds_noaug.__getitem__(idx)
        for k in range(args.n_aug):
            ds.rng.seed(42 + idx * 17 + k)
            img_a, mask_a, _ = ds.__getitem__(idx)
            fig, ax = plt.subplots(2, 3, figsize=(9, 6))
            for j, (title, ch) in enumerate([("VV orig", img0[0]), ("VH orig", img0[1]), ("mask orig", mask0[0])]):
                ax[0, j].imshow(ch.numpy(), cmap="gray" if j < 2 else "Reds", vmin=-50 if j < 2 else 0, vmax=10 if j < 2 else 1)
                ax[0, j].set_title(title)
                ax[0, j].axis("off")
            for j, (title, ch) in enumerate([("VV aug", img_a[0]), ("VH aug", img_a[1]), ("mask aug", mask_a[0])]):
                ax[1, j].imshow(ch.numpy(), cmap="gray" if j < 2 else "Reds", vmin=-50 if j < 2 else 0, vmax=10 if j < 2 else 1)
                ax[1, j].set_title(title)
                ax[1, j].axis("off")
            # Check spatial alignment via mask equality after inverse is non-trivial; assert same shape
            assert img0.shape == img_a.shape and mask0.shape == mask_a.shape
            fig.suptitle(item["sample_id"] + f" aug#{k}")
            fig.tight_layout()
            fig.savefig(out_dir / f"{item['sample_id']}_aug{k}.png", dpi=120)
            plt.close(fig)
    print("wrote augmentation panels to %s" % out_dir)
    return 0


def _pick_tiny_subset(train_rows, sm, n: int = 20) -> List:
    by_class = {"oil": [], "lookalike": [], "no_oil": []}
    for r in train_rows:
        by_class.setdefault(r.klass, []).append(r)
    for k in by_class:
        by_class[k] = sorted(by_class[k], key=lambda x: x.sample_id)
    n_oil = max(1, n // 2)
    n_la = max(1, n // 4)
    n_no = max(1, n - n_oil - n_la)
    out = by_class["oil"][:n_oil] + by_class["lookalike"][:n_la] + by_class["no_oil"][:n_no]
    return sorted(out[:n], key=lambda x: x.sample_id)


def cmd_b0_recover(args) -> int:
    import matplotlib.pyplot as plt
    import torch
    from ml.evaluation import real_s1_val

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rst = _load_trainer()
    cfg = _yaml_load_config(B0_EXP)
    manifest = Path(cfg["manifest"])
    split_json = Path(cfg["split_file"])
    ck_name = args.checkpoint
    ck_path = B0_EXP / "checkpoints" / ck_name
    if not ck_path.is_file():
        raise SystemExit("missing %s" % ck_path)

    rows = rst.available_rows(manifest, split_json=split_json, strict=True)
    sm = _split_map(split_json)
    val_rows = [r for r in rows if sm.get(r.sample_id) == "VAL"]
    n_val = sum(1 for v in sm.values() if v == "VAL")

    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    base = int(ck.get("config", {}).get("model", {}).get("base_features", 32))
    model = rst.build_model("unet", in_channels=2, num_classes=1, base_features=base)
    model.load_state_dict(ck["model_state_dict"])
    model.to(dev).eval()

    prob_dir = OUT_ROOT / "b0_val_probabilities" / Path(ck_name).stem
    prob_dir.mkdir(parents=True, exist_ok=True)
    meta_path = prob_dir / "export_meta.json"

    t0 = time.time()
    print("full VAL export on %d scenes device=%s" % (len(val_rows), dev), flush=True)
    scene_results = []
    for ki, r in enumerate(sorted(val_rows, key=lambda x: x.sample_id)):
        out_npz = prob_dir / f"{r.sample_id}.npz"
        if out_npz.is_file() and not args.force:
            with np.load(out_npz) as z:
                probs = z["probs"]
                targets = z["targets"]
            scene_results.append({
                "sample_id": r.sample_id,
                "klass": r.klass,
                "probs": probs,
                "targets": targets.astype(np.uint8),
            })
            continue
        batch = rst.evaluate_split(
            model, [r], sm, ["VAL"], tile=256, device=dev,
            chunk_size=args.eval_chunk_size, sync_every=2,
            cooldown_s=args.eval_cooldown_ms / 1000.0,
        )
        if not batch:
            raise SystemExit("VAL scene failed to load: %s" % r.sample_id)
        res = batch[0]
        np.savez_compressed(
            out_npz,
            probs=res["probs"].astype(np.float32),
            targets=(res["targets"] > 0).astype(np.uint8),
            klass=res["klass"],
        )
        scene_results.append(res)
        if (ki + 1) % 10 == 0 or ki == 0:
            print("  [export] %d/%d scenes  %.0fs" % (ki + 1, len(val_rows), time.time() - t0), flush=True)

    if len(scene_results) != n_val:
        raise SystemExit("expected %d VAL scenes, got %d" % (n_val, len(scene_results)))

    recs = [
        real_s1_val.scene_record(r["sample_id"], r["klass"], r["probs"], r["targets"])
        for r in scene_results
    ]
    table = real_s1_val.table_from_records(recs)
    summ = real_s1_val.summarize(table, n_boot=min(args.bootstrap, 500), seed=42)
    extra = _interp_threshold_metric(summ["by_threshold"], target_recall=0.50, target_precision=0.85)
    extra.update(_interp_threshold_metric(summ["by_threshold"], target_recall=0.85))
    summ["operating_points_085"] = extra

    # Per-scene FP pixels at report threshold
    th_rep = summ["report_threshold"]
    th_arr = np.array([row["threshold"] for row in summ["by_threshold"]])
    j = int(np.argmin(np.abs(th_arr - th_rep)))
    counts = np.asarray(table["counts"], dtype=np.int64)
    klass = np.asarray(table["klass"])
    fp_pix = counts[:, j, 1]
    per_scene_fp = []
    for i, sid in enumerate(table["sample_id"]):
        per_scene_fp.append({
            "sample_id": str(sid),
            "klass": str(klass[i]),
            "fp_pixels_at_report_thr": int(fp_pix[i]),
            "gt_positive_pixels": int(table["gt_pixels"][i]),
        })
    summ["per_scene_fp_at_report_threshold"] = per_scene_fp
    med = float(np.median(fp_pix))
    p95 = float(np.percentile(fp_pix, 95))
    summ["fp_pixel_distribution_at_report"] = {"median": med, "p95": p95}

    out_summ = OUT_ROOT / "b0_full_validation_summary.json"
    out_summ.write_text(json.dumps(summ, indent=1), encoding="utf-8")

    # PR curve plot
    fig, ax = plt.subplots(figsize=(6, 5))
    precs, recs = [], []
    for row in summ["by_threshold"]:
        precs.append(row["global"]["precision"])
        recs.append(row["global"]["recall"])
    ax.plot(recs, precs, lw=1)
    ax.set_xlabel("Recall (global pixel)")
    ax.set_ylabel("Precision (global pixel)")
    ax.set_title("B0 epoch %s full VAL PR (grid)" % ck.get("epoch"))
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT_ROOT / "b0_pr_curve.png", dpi=150)
    plt.close(fig)

    # FP by class boxplot at report threshold
    fig2, ax2 = plt.subplots()
    data = [fp_pix[klass == k] for k in ("oil", "no_oil", "lookalike")]
    ax2.boxplot(data, labels=["oil", "no_oil", "lookalike"])
    ax2.set_ylabel("FP pixels @ thr %.2f" % th_rep)
    ax2.set_title("Per-scene FP distribution")
    fig2.savefig(OUT_ROOT / "b0_fp_by_class.png", dpi=150)
    plt.close(fig2)

    # Overlay subset
    ov_dir = OUT_ROOT / "overlays" / Path(ck_name).stem
    ov_dir.mkdir(parents=True, exist_ok=True)
    for res in sorted(scene_results, key=lambda x: x["sample_id"])[: args.n_overlays]:
        sid = res["sample_id"]
        pred = res["probs"] >= th_rep
        gt = res["targets"] > 0
        fig, ax = plt.subplots(1, 3, figsize=(10, 3))
        ax[0].imshow(res["probs"], vmin=0, vmax=1)
        ax[0].set_title("prob")
        ax[1].imshow(gt, cmap="Reds")
        ax[1].set_title("GT")
        ax[2].imshow(pred, cmap="Blues")
        ax[2].set_title("pred@%.2f" % th_rep)
        for a in ax:
            a.axis("off")
        fig.suptitle(sid)
        fig.savefig(ov_dir / f"{sid}.png", dpi=100)
        plt.close(fig)

    meta_path.write_text(json.dumps({
        "experiment": "b0_real_s1_unet_seed42",
        "checkpoint": ck_name,
        "checkpoint_epoch": ck.get("epoch"),
        "manifest": str(manifest),
        "split": str(split_json),
        "n_val_scenes": n_val,
        "protocol": real_s1_val.PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 1),
        "git_commit": _git_commit(),
        "existing_epoch18_summary": str(B0_EXP / "val" / "epoch_18_summary.json"),
    }, indent=2), encoding="utf-8")

    md = [
        "# B0 full validation report (Stage 0 recovery)\n",
        "\n## Checkpoint\n",
        f"- Path: `{ck_path}`\n",
        f"- Epoch in checkpoint: **{ck.get('epoch')}**\n",
        f"- Official best per `B0_STOPPED_BY_USER.md`: epoch **18**, `val_ap_grid=0.1067`\n",
        "\n## Protocol\n",
        f"- {summ['n_scenes']} VAL scenes (`real_s1_full_val_v1`)\n",
        f"- AP_grid: **{summ['ap_grid_global']}**\n",
        f"- Report threshold: **{summ['report_threshold']}** ({summ['report_rule']})\n",
        "\n## Operating points\n",
        json.dumps(extra, indent=2),
        "\n\n## Probabilities\n",
        f"- Saved under `{prob_dir}` (one npz per scene: probs, targets, klass)\n",
        "\n## Headline\n",
        real_s1_val.headline(summ) + "\n",
    ]
    (OUT_ROOT / "b0_full_validation_report.md").write_text("".join(md), encoding="utf-8")
    print(real_s1_val.headline(summ))
    print("wrote", OUT_ROOT / "b0_full_validation_report.md")
    return 0


def cmd_tiny_overfit(args) -> int:
    import torch
    from torch.utils.data import DataLoader
    from ml.data.real.dataset import RealS1Dataset, available_rows
    from ml.evaluation.metrics import pixel_metrics_from_counts

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rst = _load_trainer()
    rows = available_rows(MANIFEST_V2, split_json=SPLIT_V2, strict=True)
    sm = _split_map(SPLIT_V2)
    train_rows = [r for r in rows if sm.get(r.sample_id) == "TRAIN"]
    subset_rows = _pick_tiny_subset(train_rows, sm, n=args.n_scenes)
    sid_set = {r.sample_id for r in subset_rows}
    (OUT_ROOT / "tiny_overfit_scene_ids.json").write_text(
        json.dumps([r.sample_id for r in subset_rows], indent=2), encoding="utf-8"
    )

    from ml.data.real.dataset import default_cache_dir

    ds = RealS1Dataset(
        subset_rows, ["TRAIN"], tile=256, split_map=sm,
        augment=not args.no_augment, seed=42,
        positive_fraction=float(args.positive_fraction), crops_per_image=args.crops,
        cache_dir=default_cache_dir(),
    )
    # indices 0..len-1 map to subset_rows order
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    dev = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    model = rst.build_model("unet", in_channels=2, num_classes=1, base_features=32).to(dev)
    pos_w = float(args.pos_weight) if args.pos_weight > 0 else rst._compute_pos_weight(subset_rows)
    loss_fn = rst.BCEWithDiceLoss(pos_weight=pos_w, dice_mode="per_sample").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n, dices, dices_all = 0.0, 0, [], []
        for x, y, _ in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            n += 1
            with torch.no_grad():
                p = torch.sigmoid(logits)
                tp = (p * y).sum()
                d = (2 * tp + 1e-5) / (p.sum() + y.sum() + 1e-5)
                dices.append(float(d))
        train_dice_batch = float(np.mean(dices)) if dices else 0.0
        raster_dice = hist[-1]["train_dice_raster"] if hist else 0.0
        oil_dice = hist[-1].get("train_dice_oil_raster", 0.0) if hist else 0.0
        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            model.eval()
            oil_dices: List[float] = []
            tp = fp = fn = 0
            with torch.no_grad():
                ev = rst.evaluate_split(
                    model, subset_rows, sm, ["TRAIN"], tile=256, device=dev,
                    chunk_size=8, sync_every=0, cooldown_s=0,
                )
            for row in ev:
                pred = (row["probs"] >= 0.5).astype(np.uint8)
                gt = (row["targets"] > 0).astype(np.uint8)
                tp += int((pred & gt).sum())
                fp += int((pred & (1 - gt)).sum())
                fn += int(((1 - pred) & gt).sum())
                if row["klass"] == "oil" and gt.sum() > 0:
                    ot = int((pred & gt).sum())
                    ofp = int((pred & (1 - gt)).sum())
                    ofn = int(((1 - pred) & gt).sum())
                    oil_dices.append(
                        float(pixel_metrics_from_counts(ot, ofp, ofn, 0)["dice"])
                    )
            m = pixel_metrics_from_counts(tp, fp, fn, 0)
            raster_dice = float(m["dice"])
            oil_dice = float(np.mean(oil_dices)) if oil_dices else 0.0
        hist.append({
            "epoch": ep, "loss": tot / max(n, 1),
            "train_dice_batch": train_dice_batch,
            "train_dice_raster": raster_dice,
            "train_dice_oil_raster": oil_dice,
        })
        print(
            "epoch %d loss=%.4f batch_dice=%.4f raster_dice=%.4f oil_raster=%.4f"
            % (ep, hist[-1]["loss"], train_dice_batch, raster_dice, oil_dice),
            flush=True,
        )
        gate_dice = oil_dice if args.gate_oil_only else raster_dice
        if gate_dice >= args.dice_gate:
            break

    passed = (hist[-1].get("train_dice_oil_raster" if args.gate_oil_only else "train_dice_raster", 0)
              >= args.dice_gate)
    result = {
        "passed": passed,
        "dice_gate": args.dice_gate,
        "epochs_run": len(hist),
        "final_train_dice_raster": hist[-1]["train_dice_raster"],
        "final_train_dice_oil_raster": hist[-1].get("train_dice_oil_raster"),
        "final_train_dice_batch": hist[-1]["train_dice_batch"],
        "gate_oil_only": bool(args.gate_oil_only),
        "pos_weight": pos_w,
        "positive_fraction": float(args.positive_fraction),
        "n_scenes": len(subset_rows),
        "augment": not args.no_augment,
        "history": hist,
    }
    (OUT_ROOT / "tiny_overfit_gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not passed:
        print(
            "STOP: tiny-overfit gate FAILED (raster dice %.4f < %.2f)"
            % (hist[-1]["train_dice_raster"], args.dice_gate)
        )
        return 2
    print("tiny-overfit gate PASSED")
    return 0


def cmd_write_registry(_args) -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    reg = OUT_ROOT / "experiment_registry.csv"
    if not reg.exists():
        reg.write_text(
            "experiment_id,stage,dataset,manifest_version,split,architecture,seed,status,notes\n",
            encoding="utf-8",
        )
    print("registry at", reg)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="REAL_S1 Stage 0 pipeline verification")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit-zeros")
    sub.add_parser("audit-normalization")
    aa = sub.add_parser("audit-augmentation")
    aa.add_argument("--n-scenes", type=int, default=3)
    aa.add_argument("--n-aug", type=int, default=2)

    br = sub.add_parser("b0-recover")
    br.add_argument("--checkpoint", default="checkpoint_best.pt")
    br.add_argument("--bootstrap", type=int, default=200)
    br.add_argument("--eval-chunk-size", type=int, default=4)
    br.add_argument("--eval-cooldown-ms", type=int, default=200)
    br.add_argument("--n-overlays", type=int, default=12)
    br.add_argument("--cpu", action="store_true")
    br.add_argument("--force", action="store_true", help="re-export scenes even if npz exists")

    to = sub.add_parser("tiny-overfit")
    to.add_argument("--cpu", action="store_true")
    to.add_argument("--n-scenes", type=int, default=20)
    to.add_argument("--epochs", type=int, default=80)
    to.add_argument("--dice-gate", type=float, default=0.90)
    to.add_argument("--eval-every", type=int, default=5, help="full-raster eval frequency (epochs)")
    to.add_argument("--gate-oil-only", action="store_true", default=True,
                    help="pass gate on mean oil-scene raster Dice (default)")
    to.add_argument("--gate-global-raster", dest="gate_oil_only", action="store_false")
    to.add_argument("--batch-size", type=int, default=4)
    to.add_argument("--crops", type=int, default=8)
    to.add_argument("--lr", type=float, default=1e-3)
    to.add_argument("--pos-weight", type=float, default=-1)
    to.add_argument("--no-augment", action="store_true", default=True)
    to.add_argument("--augment", dest="no_augment", action="store_false")
    to.add_argument("--positive-fraction", type=float, default=1.0)

    sub.add_parser("write-registry")

    args = ap.parse_args()
    cmds = {
        "audit-zeros": cmd_audit_zeros,
        "audit-normalization": cmd_audit_normalization,
        "audit-augmentation": cmd_audit_augmentation,
        "b0-recover": cmd_b0_recover,
        "tiny-overfit": cmd_tiny_overfit,
        "write-registry": cmd_write_registry,
    }
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())