"""
Staged scientific training for the REAL S1 pilot corpus (RP-44 pipeline).

  --stage tiny     : memorization check on a handful of TRAIN oil images.
  --stage baseline : U-Net VV+VH, BCE+Dice, AdamW, VAL early stopping,
                     threshold scan on VAL only (TEST/LOCKED_TEST untouched).

Every run writes experiments/runs/<date>_<desc>_seed<N>/ with config.yaml,
metrics.json, model.pt, metadata.json and (baseline) val predictions. No
fabricated numbers: all metrics come from compute_pixel_metrics on real
predictions; thresholding is optimized on the validation split only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import storage
from ml.data.real.dataset import RealS1Dataset, downloaded_rows, tile_coords
from ml.evaluation.metrics import compute_pixel_metrics
from ml.models.registry import build_model

MANIFEST_CSV = Path("data/manifests/REAL_S1_V1.csv")
SPLIT_JSON = Path("data/splits/real_s1_v1_split.json")
RUNS_DIR = Path("experiments/runs")


class BCEWithDiceLoss(nn.Module):
    def __init__(self, pos_weight: float = 0.0):
        super().__init__()
        if pos_weight and pos_weight > 0.0:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(1, 2, 3)) + 1e-6
        den = (probs + targets).sum(dim=(1, 2, 3)) + 1e-6
        dice = 1.0 - (num / den).mean()
        return bce + dice


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


def device_info() -> dict:
    return {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else [],
        "torch_version": str(torch.__version__),
        "python_version": sys.version.split()[0],
    }


def git_commit() -> str:
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, cwd=os.getcwd())
        return out.stdout.strip() if out.returncode == 0 else "not_a_git_repo"
    except Exception:  # noqa: BLE001
        return "unknown"


def git_dirty() -> bool:
    try:
        import subprocess
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                             text=True, cwd=os.getcwd())
        return bool(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return False


@torch.no_grad()
def evaluate_split(model: nn.Module, rows, split_map, splits, tile=256, device="cpu"):
    """Full-coverage raster tiling; returns stitched probs + targets per image."""
    samples = [r for r in rows if split_map.get(r.sample_id) in splits]
    results = []
    for r in sorted(samples, key=lambda x: x.sample_id):
        img, mask = _load_pair(r)
        if img is None:
            continue
        probs = np.zeros(mask.shape, dtype=np.float32)
        coords = tile_coords(mask.shape[0], mask.shape[1], tile)
        for i in range(0, len(coords), 16):
            chunk = coords[i:i + 16]
            tiles = torch.stack([
                torch.from_numpy(img[y1:y2, x1:x2]).permute(2, 0, 1).float()
                for (y1, y2, x1, x2) in chunk
            ]).to(device)
            logits = model(tiles)
            batch_probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            for (y1, y2, x1, x2), p in zip(chunk, batch_probs):
                probs[y1:y2, x1:x2] = p
        results.append({"sample_id": r.sample_id, "klass": r.klass,
                        "probs": probs, "targets": mask})
    return results


def _load_pair(r):
    import tifffile
    try:
        with tifffile.TiffFile(r.image_abs_path, mode="r") as tf:
            img = np.asarray(tf.asarray(), dtype=np.float32)
        if img.ndim == 3 and img.shape[0] in (1, 2) and img.shape[1] > img.shape[2]:
            img = img.transpose(1, 2, 0)
        img = np.clip(img, -50.0, 10.0)
        with tifffile.TiffFile(storage.abspath(r.mask_rel_path), mode="r") as tf:
            mask = np.asarray(tf.asarray(), dtype=np.uint8)
        return img, mask
    except Exception:  # noqa: BLE001
        return None, None


def aggregate_metrics(results, threshold: float):
    """Whole-split pixel metrics + oil-class-only + positives-only Dice/IoU."""
    t_all, p_all, pr_all = [], [], []
    for r in results:
        t_all.append(r["targets"].ravel())
        p_all.append((r["probs"] >= threshold).astype(np.uint8).ravel())
        pr_all.append(r["probs"].ravel())
    t_a = np.concatenate(t_all)
    p_a = np.concatenate(p_all)
    pr_a = np.concatenate(pr_all)
    met = compute_pixel_metrics(t_a, p_a, pr_a)

    oil = [r for r in results if r["klass"] == "oil"]
    if oil:
        to = np.concatenate([r["targets"].ravel() for r in oil])
        po = np.concatenate([(r["probs"] >= threshold).astype(np.uint8).ravel() for r in oil])
        pr_o = np.concatenate([r["probs"].ravel() for r in oil])
        met_oil = compute_pixel_metrics(to, po, pr_o)
        met["oil_only"] = {k: v for k, v in met_oil.items() if k != "oil_only"}
        met["oil_positive_pixels"] = int((to == 1).sum())
    else:
        met["oil_only"] = None
        met["oil_positive_pixels"] = 0

    met["n_images"] = len(results)
    met["threshold"] = threshold
    pos = int((t_a == 1).sum())
    met["total_pixels"] = int(t_a.size)
    met["positive_pixels"] = pos
    met["positive_fraction"] = round(pos / t_a.size, 6) if t_a.size else 0.0
    return met


def threshold_scan(results, thresholds):
    out = []
    for th in thresholds:
        out.append(aggregate_metrics(results, th))
    return out


def _write_environment_json(run_dir: Path) -> Path:
    import platform
    env = device_info()
    ram_gb, disk_free_gb = None, None
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
        disk_free_gb = round(psutil.disk_usage(str(run_dir)).free / (1024 ** 3), 1)
    except Exception:  # noqa: BLE001 (psutil optional)
        import shutil
        disk_free_gb = round(shutil.disk_usage(run_dir).free / (1024 ** 3), 1)
    env.update({
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "ram_gb": ram_gb,
        "disk_free_gb": disk_free_gb,
    })
    out = run_dir / "environment.json"
    out.write_text(json.dumps(env, indent=2), encoding="utf-8")
    return out


def _logf(log_fh, msg):
    print(msg, flush=True)
    log_fh.write(msg + "\n")
    log_fh.flush()


def _fig_training_curve(run_dir: Path, history) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(eps, [h["train_loss"] for h in history], ".-", color="tab:blue", label="train_loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    for key, color in (("train_iou", "tab:green"), ("train_dice", "tab:orange"),
                       ("val_iou", "tab:red"), ("val_dice", "tab:purple")):
        vals = [h.get(key) for h in history if h.get(key) is not None]
        es = [h["epoch"] for h in history if h.get(key) is not None]
        if vals:
            ax2.plot(es, vals, ".-", color=color, label=key)
    ax2.set_ylabel("IoU / Dice")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8)
    fig.tight_layout()
    out = run_dir / "training_curve.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def _fig_validation_curve(run_dir: Path, history) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps = [h["epoch"] for h in history if h.get("val_iou") is not None]
    if not eps:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, color, label in (("val_loss", "tab:blue", "val_loss"),
                              ("val_iou", "tab:red", "val_iou"),
                              ("val_dice", "tab:purple", "val_dice")):
        pts = [(h["epoch"], h[key]) for h in history if h.get(key) is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ".-", color=color, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("metric")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = run_dir / "validation_curve.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


@torch.no_grad()
def _fig_sample_predictions(run_dir: Path, model, rows, split_map, split_name,
                            device="cpu", n=3, tile=256) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [r for r in rows if split_map.get(r.sample_id) == split_name][:n]
    if not sel:
        return None
    fig, axes = plt.subplots(len(sel), 4, figsize=(14, 3.5 * len(sel)))
    if len(sel) == 1:
        axes = axes[None, :]
    for i, r in enumerate(sel):
        img, mask = _load_pair(r)
        if img is None:
            continue
        probs = np.zeros(mask.shape, dtype=np.float32)
        for (y1, y2, x1, x2) in tile_coords(mask.shape[0], mask.shape[1], tile):
            t = torch.from_numpy(img[y1:y2, x1:x2]).permute(2, 0, 1).float().unsqueeze(0).to(device)
            logits = model(t)
            probs[y1:y2, x1:x2] = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
        pred = (probs >= 0.5).astype(np.uint8)
        vmin, vmax = np.percentile(img[..., 0], (1, 99))
        axes[i, 0].imshow(img[..., 0], cmap="gray", vmin=vmin, vmax=vmax)
        axes[i, 0].set_title("input VV %s" % r.sample_id)
        axes[i, 1].imshow(mask, cmap="jet", vmin=0, vmax=1)
        axes[i, 1].set_title("GT mask")
        axes[i, 2].imshow(probs, cmap="jet", vmin=0, vmax=1)
        axes[i, 2].set_title("pred prob")
        axes[i, 3].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 3].set_title("pred >= 0.5")
        for a in axes[i]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    out = run_dir / "sample_predictions.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def run_tiny(args, cfg: dict, rows, split_map, device) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / ("%s_tiny_overfit" % stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(run_dir / "training.log", "w", encoding="utf-8")
    _logf(log_fh, "== tiny overfit (memorization check, TRAIN-only) ==")

    train = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    val_rows = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    pick = _pick_oil_positives(train, args.tiny_images)
    if not pick:
        raise SystemExit("no TRAIN oil images with positive masks; can't overfit")
    _logf(log_fh, "tiny images: %s" % ", ".join(r.sample_id for r in pick))
    _logf(log_fh, "VAL images available for inference: %d" % len(val_rows))

    ds = RealS1Dataset(pick, ["TRAIN"], split_map=split_map, augment=args.augment, seed=args.seed, crops_per_image=args.crops)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         num_workers=args.workers)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=args.base_features).to(device)
    loss_fn = BCEWithDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    predictions_dir = run_dir / "val_predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        tp, fp, fn = 0, 0, 0
        for img, mask, _meta in loader:
            img = img.to(device)
            mask = mask.to(device)
            opt.zero_grad()
            logits = model(img)
            loss = loss_fn(logits, mask)
            loss.backward()
            opt.step()
            tot += loss.item() * img.size(0)
            n += img.size(0)
            prob = torch.sigmoid(logits.detach())
            pred = (prob >= 0.5).float()
            tp += int((pred * mask).sum().item())
            fp += int((pred * (1 - mask)).sum().item())
            fn += int(((1 - pred) * mask).sum().item())
        tl = tot / max(n, 1)
        tiou = tp / max(tp + fp + fn, 1.0)
        tdice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        hist = {"epoch": epoch, "train_loss": tl, "train_iou": tiou, "train_dice": tdice}
        history.append(hist)

        model.eval()
        if epoch % 5 == 0 or epoch == args.epochs:
            val_res = evaluate_split(model, val_rows, split_map, ["VAL"], tile=256, device=device)
            val_met = aggregate_metrics(val_res, 0.5)
            hist["val_loss"] = _raster_loss(model, val_rows, split_map, device)
            hist["val_iou"] = val_met["iou"]
            hist["val_dice"] = val_met["dice"]
            _logf(log_fh, "  epoch %02d train_loss=%.4f train_iou=%.4f train_dice=%.4f "
                          "val_iou=%.4f val_dice=%.4f" % (
                epoch, tl, tiou, tdice, val_met["iou"], val_met["dice"]))
        else:
            _logf(log_fh, "  epoch %02d train_loss=%.4f train_iou=%.4f train_dice=%.4f" % (
                epoch, tl, tiou, tdice))
    dur = time.time() - t0

    # final memorization metrics on the same 64-tile grid per image
    model.eval()
    results = evaluate_split(model, pick, split_map, ["TRAIN"], tile=256, device=device)
    final = {k: v for k, v in aggregate_metrics(results, 0.5).items() if k != "oil_only"}
    final["loss_final"] = history[-1]["train_loss"]
    final["loss_initial"] = history[0]["train_loss"] if history else None

    val_res = evaluate_split(model, val_rows, split_map, ["VAL"], tile=256, device=device)
    final_val = {k: v for k, v in aggregate_metrics(val_res, 0.5).items() if k != "oil_only"}
    final_val["loss"] = _raster_loss(model, val_rows, split_map, device)
    final_val["n_images"] = len(val_res)

    torch.save(model.state_dict(), run_dir / "model.pt")
    torch.save({r["sample_id"]: {"probs": r["probs"], "targets": r["targets"],
                                 "klass": r["klass"]} for r in val_res},
               run_dir / "val_predictions.pt")

    cfg["stage"] = "tiny_overfit"
    _save_run(run_dir, cfg, history, {**final, "val": final_val}, model,
              extra={"tiny_images": [r.sample_id for r in pick],
                     "final_metrics": final, "val_metrics": final_val,
                     "seconds": round(dur, 1)})
    _write_environment_json(run_dir)
    _fig_training_curve(run_dir, history)
    _fig_validation_curve(run_dir, history)
    _fig_sample_predictions(run_dir, model, (pick + val_rows), split_map, "TRAIN",
                            device=device, n=2)
    _fig_sample_predictions(run_dir, model, val_rows, split_map, "VAL",
                            device=device, n=1)
    _logf(log_fh, "tiny overfit DONE in %.1fs, final train loss=%.4f" % (dur, final["loss_final"]))
    log_fh.close()
    return run_dir


@torch.no_grad()
@torch.no_grad()
def _raster_loss(model: nn.Module, rows, split_map, device="cpu", tile: int = 256) -> float:
    """Mean BCE+Dice loss over full-raster tiles (used for the tiny VAL curve)."""
    loss_fn = BCEWithDiceLoss()
    tot, n = 0.0, 0
    for r in rows:
        img, mask = _load_pair(r)
        if img is None:
            continue
        for (y1, y2, x1, x2) in tile_coords(mask.shape[0], mask.shape[1], tile):
            t = torch.from_numpy(img[y1:y2, x1:x2]).permute(2, 0, 1).float().unsqueeze(0).to(device)
            m = torch.from_numpy(mask[y1:y2, x1:x2]).float().unsqueeze(0).unsqueeze(0).to(device)
            tot += loss_fn(model(t), m).item()
            n += 1
    return tot / max(n, 1)


def run_baseline(args, cfg: dict, rows, split_map, device) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / ("%s_baseline_unet_seed%d" % (stamp, args.seed))
    run_dir.mkdir(parents=True, exist_ok=True)
    print("== baseline U-Net (VAL early stopping + threshold on VAL only) ==", flush=True)
    print("run_dir: %s" % run_dir, flush=True)

    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    val_rows = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    if args.train_images > 0:
        train_rows = _pick_oil_positives(train_rows, args.train_images)
    print("train images: %d | val images: %d" % (len(train_rows), len(val_rows)), flush=True)

    pos_weight = args.pos_weight
    if args.pos_weight < 0.0 and len(train_rows):
        pos_weight = _compute_pos_weight(train_rows)
    print("pos_weight (TRAIN neg/pos): %.1f | positive_fraction: %.2f" % (
        pos_weight, args.positive_fraction), flush=True)

    cfg["augment_train"] = True
    ds = RealS1Dataset(train_rows, ["TRAIN"], split_map=split_map, augment=True,
                       crops_per_image=args.crops, positive_fraction=args.positive_fraction,
                       seed=args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         num_workers=args.workers)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=args.base_features).to(device)
    loss_fn = BCEWithDiceLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
    best_dice, best_epoch, patience = -1.0, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        tp, fp, fn = 0, 0, 0
        t_ep = time.time()
        for img, mask, _meta in loader:
            img = img.to(device)
            mask = mask.to(device)
            opt.zero_grad()
            logits = model(img)
            loss = loss_fn(logits, mask)
            loss.backward()
            opt.step()
            tot += loss.item() * img.size(0)
            n += img.size(0)
            prob = torch.sigmoid(logits.detach())
            pred = (prob >= 0.5).float()
            tp += int((pred * mask).sum().item())
            fp += int((pred * (1 - mask)).sum().item())
            fn += int(((1 - pred) * mask).sum().item())
        tl = tot / max(n, 1)
        tiou = tp / max(tp + fp + fn, 1.0)
        tdice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        ep_s = time.time() - t_ep

        model.eval()
        val_res = evaluate_split(model, val_rows, split_map, ["VAL"], tile=256, device=device)
        val_met = aggregate_metrics(val_res, 0.5)
        hist = {"epoch": epoch, "train_loss": tl, "train_iou": tiou, "train_dice": tdice,
                "val_dice": val_met["dice"], "val_iou": val_met["iou"], "epoch_seconds": round(ep_s, 1)}
        history.append(hist)
        print("  epoch %02d train_loss=%.4f train_iou=%.4f train_dice=%.4f "
              "val_dice=%.4f val_iou=%.4f [%ds]" % (
            epoch, tl, tiou, tdice, val_met["dice"], val_met["iou"], ep_s), flush=True)

        if val_met["dice"] > best_dice:
            best_dice, best_epoch, patience = val_met["dice"], epoch, 0
            torch.save(model.state_dict(), run_dir / "model.pt")
        else:
            patience += 1
            if patience >= args.patience:
                print("  early stopping at epoch %d (patience %d)" % (epoch, args.patience), flush=True)
                break
    dur = time.time() - t0

    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    model.eval()
    val_res = evaluate_split(model, val_rows, split_map, ["VAL"], tile=256, device=device)
    thresholds = [round(0.25 + 0.05 * i, 2) for i in range(11)]
    scan = threshold_scan(val_res, thresholds)
    best = max(scan, key=lambda m: m["dice"])

    metrics = {
        "stage": "baseline",
        "best_val_epoch": best_epoch,
        "best_val_dice": best_dice,
        "pos_weight": pos_weight,
        "positive_fraction": args.positive_fraction,
        "train_images": len(train_rows),
        "threshold_scan": scan,
        "selected": {k: v for k, v in best.items() if not isinstance(v, dict)},
        "history": history,
        "training_seconds": round(dur, 1),
        "val_predictions_file": "val_predictions.pt",
    }
    cfg["stage"] = "baseline"
    _save_run(run_dir, cfg, history, metrics, model, extra={
        "val_predictions": val_res, "selected_metrics": best,
        "best_epoch": best_epoch, "seconds": round(dur, 1)})
    print("\nbaseline DONE in %.1fs | best val dice=%.4f @epoch %d | selected thr=%.2f" % (
        dur, best_dice, best_epoch, best["threshold"]), flush=True)
    return run_dir


def _pair_has_positive(r) -> bool:
    _, mask = _load_pair(r)
    return mask is not None and bool((mask > 0).any())


def _pick_oil_positives(rows, n: int):
    """First N TRAIN oil images with positive masks (tiny-style selection)."""
    oil_pos = [r for r in rows if r.klass == "oil"]
    pick = [r for r in oil_pos if _pair_has_positive(r)][: n]
    fill = [r for r in oil_pos if r not in pick][: max(0, n - len(pick))]
    return pick + fill


def _compute_pos_weight(rows) -> float:
    """Classic BCE pos_weight = negative/positive pixels, TRAIN masks only."""
    tp, tn = 0, 0
    for r in rows:
        _, mask = _load_pair(r)
        if mask is None:
            continue
        n = int((mask > 0).sum())
        tp += n
        tn += mask.size - n
    if tp == 0:
        return 0.0
    return tn / tp


def _save_run(run_dir: Path, cfg: dict, history, metrics, model, extra=None):
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    meta = {
        "git_commit": git_commit(), "git_dirty": bool(git_dirty()),
        "device": device_info(), "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if extra and "val_predictions" in extra:
        torch.save({r["sample_id"]: {"probs": r["probs"], "targets": r["targets"],
                                     "klass": r["klass"]}
                    for r in extra["val_predictions"]},
                   run_dir / "val_predictions.pt")
        extra = {k: v for k, v in extra.items() if k != "val_predictions"}
    payload = {"metrics": metrics, "extra": extra or {}, "history": history,
               "config": cfg, "metadata": meta}
    (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=float),
                                          encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tiny", "baseline"], required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--base-features", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0,
                    help="dataloader workers (0 recommended on Windows CPU: avoids "
                         "spawn overhead and cache duplication)")
    ap.add_argument("--tiny-images", type=int, default=4)
    ap.add_argument("--augment", action="store_true",
                    help="tiny-stage augmentation (baseline always augments)")
    ap.add_argument("--positive-fraction", type=float, default=0.0,
                    help="probability a sampled crop is drawn from windows with >=1 "
                         "GT positive pixel (0.0 = uniform random, current default)")
    ap.add_argument("--pos-weight", type=float, default=-1.0,
                    help="BCE positive-class weight: -1=auto from TRAIN masks, "
                         "0=unweighted, >0 explicit")
    ap.add_argument("--train-images", type=int, default=0,
                    help="0 = all TRAIN rows; >0 = first N oil-positive TRAIN images "
                         "(tiny-style selection, for control experiments)")
    ap.add_argument("--crops", type=int, default=8,
                    help="random crops per image per epoch (training density)")
    ap.add_argument("--tile", type=int, default=256)
    args = ap.parse_args()

    seed_all(args.seed)
    device = device_info()
    print("device: %s | torch %s | nproc=np" % (device["device"], device["torch_version"]))
    if device["device"] == "cuda":
        print("GPU: %s" % device["gpu_names"])
    else:
        print("GPU: NOT AVAILABLE (CPU fallback)")

    if not MANIFEST_CSV.exists():
        raise SystemExit("missing %s - build manifest first" % MANIFEST_CSV)
    if not SPLIT_JSON.exists():
        raise SystemExit("missing %s - run split_real_s1.py first" % SPLIT_JSON)
    rows = downloaded_rows(MANIFEST_CSV)
    split_map = {}
    data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    for split_name, sample_ids in data["splits"].items():
        for sid in sample_ids:
            split_map[sid] = split_name.upper()
    print("downloaded+verified rows: %d" % len(rows), flush=True)

    cfg = {
        "dataset": "REAL_S1_V1 pilot", "manifest": str(MANIFEST_CSV),
        "split_file": str(SPLIT_JSON), "split_strategy": data.get("split_strategy"),
        "tile": args.tile, "channels": "VV_VH", "normalization": "clip(-50,10)",
        "loss": "BCE+Dice", "optimizer": "AdamW", "lr": args.lr,
        "weight_decay": 1e-4, "model": {"name": "unet",
        "base_features": args.base_features, "in_channels": 2},
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "crops_per_image": args.crops, "augment_train": args.augment,
        "positive_fraction": args.positive_fraction, "pos_weight": args.pos_weight,
        "train_images": args.train_images, "device": device,
    }

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage == "tiny":
        run_tiny(args, cfg, rows, split_map, args.device)
    else:
        run_baseline(args, cfg, rows, split_map, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
