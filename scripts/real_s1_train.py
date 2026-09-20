"""
MARINeX resumable REAL_S1_V1 local training runner (U-Net, VV+VH).

Interface (requirement #12):

    python scripts/real_s1_train.py --experiment baseline_unet
    python scripts/real_s1_train.py --experiment baseline_unet --tiny   # 16/25 gate
    python scripts/real_s1_train.py --experiment baseline_unet --resume # crash recovery

Experiment contract (requirement #6) -- every experiment is an immutable dir:

    experiments/real_s1/<experiment_id>/
        config.yaml                  dataset_manifest_hash.txt  split_hash.txt
        git_commit.txt               metrics.json               history.csv
        checkpoints/checkpoint_last.pt   checkpoints/checkpoint_best.pt
        logs/training.log            val_predictions.pt         training_curve.png

Checkpoint (requirement #4) saves model+optimizer+scheduler+scaler+best metric+
history after every epoch (atomic tmp+replace). Resume restores exactly from
checkpoint_last.pt and continues at epoch+1. No fabricated metrics: everything
comes from `ml/evaluation/metrics.compute_pixel_metrics` on real predictions.

GPU handling (requirement #2): CUDA auto-detect, VRAM-aware batch sizing
(measured forward+backward), AMP autocast+GradScaler on CUDA (fp32 CPU
fallback), gradient accumulation to the effective requested batch, and an OOM
guard that never destroys the run. Hardware identity (GPU name, VRAM, CUDA/
torch versions) is recorded per experiment.

The locked REAL_S1_V1 split and manifest are read-only inputs; they are never
regenerated here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from torch.amp import autocast, GradScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import scene, storage
from ml.data.real.dataset import (RealS1Dataset, available_rows, load_npz_member,
                                  tile_coords, normalize_raster)
from ml.evaluation.metrics import compute_pixel_metrics
from ml.models.registry import build_model

MANIFEST_CSV = Path("data/manifests/REAL_S1_V1.csv")
SPLIT_JSON = Path("data/splits/real_s1_v1_split.json")
EXPERIMENTS_DIR = Path("experiments/real_s1")
CHECKPOINT_FORMAT = "marinex_real_s1_experiment_v1"

HISTORY_COLS = ["epoch", "train_loss", "train_iou", "train_dice", "val_loss",
                "val_iou", "val_dice", "val_precision", "val_recall", "val_fpr",
                "val_fnr", "val_pr_auc", "val_roc_auc", "lr", "positive_fraction",
                "epoch_seconds"]


# --------------------------------------------------------------------------- #
# Loss / seeding / env
# --------------------------------------------------------------------------- #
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
    cuda = torch.cuda.is_available()
    info = {
        "device": "cuda" if cuda else "cpu",
        "cuda_available": bool(cuda),
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cuda_version": torch.version.cuda,
        "torch_version": str(torch.__version__),
        "python_version": sys.version.split()[0],
    }
    if cuda:
        free, total = torch.cuda.mem_get_info()
        info["gpu_vram_total_mib"] = round(total / 2 ** 20, 1)
        info["gpu_vram_free_mib"] = round(free / 2 ** 20, 1)
    return info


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Evaluation helpers (full-coverage raster tiling)
# --------------------------------------------------------------------------- #
def _load_pair(r):
    import tifffile
    try:
        if str(r.image_abs_path).endswith(".npz"):
            img = load_npz_member(r.image_abs_path, "img.npy", dtype=np.float32)
            mask = load_npz_member(r.image_abs_path, "mask.npy", dtype=np.uint8)
        else:
            with tifffile.TiffFile(r.image_abs_path, mode="r") as tf:
                img = np.asarray(tf.asarray(), dtype=np.float32)
            if img.ndim == 3 and img.shape[0] in (1, 2) and img.shape[1] > img.shape[2]:
                img = img.transpose(1, 2, 0)
            with tifffile.TiffFile(storage.abspath(r.mask_rel_path), mode="r") as tf:
                mask = np.asarray(tf.asarray(), dtype=np.uint8)
        return normalize_raster(img), mask
    except Exception:  # noqa: BLE001
        return None, None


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


@torch.no_grad()
def _raster_loss(model: nn.Module, rows, split_map, device="cpu", tile: int = 256) -> float:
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


def aggregate_metrics(results, threshold: float):
    """Whole-split pixel metrics + oil-class-only + positive-pixel counts."""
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
    return [aggregate_metrics(results, th) for th in thresholds]


def _fig_training_curve(exp_dir: Path, history) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps = [h["epoch"] for h in history]
    if len(eps) < 2:
        return None
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(eps, [h["train_loss"] for h in history], ".-", color="tab:blue", label="train_loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    for key, color in (("train_iou", "tab:green"), ("train_dice", "tab:orange"),
                       ("val_iou", "tab:red"), ("val_dice", "tab:purple")):
        vals = [(h["epoch"], h[key]) for h in history if h.get(key) is not None]
        if vals:
            ax2.plot([v[0] for v in vals], [v[1] for v in vals], ".-",
                     color=color, label=key)
    ax2.set_ylabel("IoU / Dice")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8)
    fig.tight_layout()
    out = exp_dir / "training_curve.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Selection / pos-weight helpers
# --------------------------------------------------------------------------- #
def _pair_has_positive(r) -> bool:
    """True when a recorded/manifest positive exists; decode only when the
    recorded column is unavailable (never for tiny selection over all rows)."""
    n = getattr(r, "positive_pixels", None)
    if n is not None:
        return bool(n and n > 0)
    _, mask = _load_pair(r)
    return mask is not None and bool((mask > 0).any())


def _pick_oil_positives(rows, n: int):
    """First N TRAIN oil images with positive masks (tiny-style selection)."""
    oil_pos = [r for r in rows if r.klass == "oil"]
    pick = [r for r in oil_pos if _pair_has_positive(r)][: n]
    fill = [r for r in oil_pos if r not in pick][: max(0, n - len(pick))]
    return pick + fill


def _pick_tiny_scenes(rows, n: int):
    """Deterministic tiny subset: oil-positives first, then sorted negatives."""
    oil = _pick_oil_positives([r for r in rows if r.klass == "oil"], n)
    need = n - len(oil)
    if need > 0:
        rest = [r for r in sorted(rows, key=lambda x: x.sample_id)
                if r.klass != "oil"][:need]
        oil = oil + rest
    return oil[:n]


def _compute_pos_weight(rows) -> float:
    """Classic BCE pos_weight = negative/positive pixels, TRAIN masks only.

    Uses recorded manifest statistics (positive_pixels + width*height) so no
    full NPZ/TIFF decode scan is required for REAL_S1_V1 (manifest complete).
    Matches dataset_report's per-row semantics exactly. Falls back to decoding
    only for legacy/incomplete rows where positive_pixels is missing.
    """
    tp = tn = 0
    for r in rows:
        n = int(r.positive_pixels) if r.positive_pixels is not None else None
        if n is None:  # recorded column missing => bounded decode fallback
            _, mask = _load_pair(r)
            if mask is None:
                continue
            n = int((mask > 0).sum())
            tn += mask.size - n
        else:
            tn += int((r.width or 0) * (r.height or 0)) - n
        tp += n
    if tp == 0:
        return 0.0
    return tn / tp


# --------------------------------------------------------------------------- #
# Dataset validation gates (requirement #9) -- abort on failure
# --------------------------------------------------------------------------- #
def dataset_report(rows, split_map, split_data: dict) -> dict:
    report = {
        "manifest_rows": len(rows),
        "downloaded_verified_rows": len([r for r in rows if r.downloaded]),
        "split": {},
    }
    all_split_ids = set()
    for ids in split_data["splits"].values():
        all_split_ids.update(ids)
    by_split = {k.upper(): [r for r in rows if split_map.get(r.sample_id) == k.upper()]
                for k in ("train", "val", "test", "locked_test")}
    for k, rs in by_split.items():
        report["split"][k] = {
            "n_scenes": len(rs),
            "classes": dict(Counter(r.klass for r in rs)),
            "not_yet_acquired_from_split": [],
        }
    for k, ids in split_data["splits"].items():
        acquired = {r.sample_id for r in rows}
        report["split"][k.upper()]["not_yet_acquired_from_split"] = sorted(set(ids) - acquired)

    dup_ids = [sid for sid, c in Counter(r.sample_id for r in rows).items() if c > 1]
    report["duplicate_sample_ids"] = dup_ids

    unassigned = sorted(r.sample_id for r in rows if r.sample_id not in all_split_ids)
    report["downloaded_rows_not_in_split"] = unassigned

    missing = []
    for r in rows:
        if not r.downloaded:
            continue
        if not Path(r.image_abs_path).exists():
            missing.append((r.sample_id, "image"))
        if not storage.abspath(r.mask_rel_path).exists():
            missing.append((r.sample_id, "mask"))
    report["missing_files"] = missing

    try:
        leak_ok = bool(scene.assert_no_leakage(split_data))
        report["leakage_detected"] = not leak_ok
        report["leakage_reason"] = "" if leak_ok else "assert_no_leakage FALSE"
    except AssertionError as exc:
        report["leakage_detected"] = True
        report["leakage_reason"] = str(exc)

    train_rows = by_split["TRAIN"]
    tp = tn = 0
    for r in train_rows:
        n = int(r.positive_pixels) if r.positive_pixels is not None else None
        if n is None:  # recorded column missing => bounded decode fallback
            _, mask = _load_pair(r)
            if mask is None:
                continue
            n = int((mask > 0).sum())
            tn += mask.size - n
        else:
            tn += int((r.width or 0) * (r.height or 0)) - n
        tp += n
    report["oil_positive_fraction"] = round(tp / max(tp + tn, 1), 6) if (tp + tn) else 0.0
    report["train_positive_pixels"] = tp
    report["train_total_pixels"] = tp + tn

    failures = []
    warns = []
    if report.get("leakage_detected"):
        failures.append("split leakage detected: %s"
                        % report.get("leakage_reason", "unknown"))
    if report["duplicate_sample_ids"]:
        failures.append("duplicate sample ids: %s" % sorted(report["duplicate_sample_ids"]))
    if report["missing_files"]:
        failures.append("missing downloaded files: %d" % len(report["missing_files"]))
    if report["downloaded_rows_not_in_split"]:
        failures.append("downloaded rows absent from split (stale split): %s"
                        % report["downloaded_rows_not_in_split"][:5])
    for k in ("TRAIN", "VAL", "TEST"):
        ids = report["split"].get(k, {})
        if ids.get("n_scenes", 0) < 1:
            failures.append("split %s has no acquired scenes (run prepare/fetch)" % k)
        if ids.get("not_yet_acquired_from_split"):
            warns.append("split %s still acquiring (%d of %d split scenes on disk)"
                         % (k, ids["n_scenes"],
                            len(ids["not_yet_acquired_from_split"]) + ids["n_scenes"]))
    report["gate_passed"] = not failures
    report["failures"] = failures
    report["warnings"] = warns
    return report


# --------------------------------------------------------------------------- #
# Hardware sizing (requirement #2)
# --------------------------------------------------------------------------- #
def measure_max_batch(model, tile: int, device: str, max_batch: int = 64,
                      trials: int = 2) -> int:
    """Largest per-step batch that completes forward+backward (CUDA only).

    The probe runs forward/loss/backward + optimizer.step() on the model it is
    given; weights are snapshot before and restored after so the caller's model
    begins training from identical initial weights regardless of the probe.
    """
    if device == "cpu":
        return min(max_batch, 16)
    _pre = {k: v.detach().clone().to("cpu", copy=True)
            for k, v in model.state_dict().items()}
    model.train()
    try:
        for cand in (max_batch, max_batch // 2, max_batch // 4, 8, 4, 2):
            if cand < 1:
                break
            ok = True
            for _ in range(trials):
                try:
                    x = torch.randn(cand, 2, tile, tile, device=device)
                    y = torch.zeros(cand, 1, tile, tile, device=device)
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    opt.zero_grad()
                    loss = BCEWithDiceLoss()(model(x), y)
                    loss.backward()
                    opt.step()
                    torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError:  # type: ignore[attr-defined]
                    torch.cuda.empty_cache()
                    ok = False
                    break
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    torch.cuda.empty_cache()
                    ok = False
                    break
            if ok:
                return cand
        return 1
    finally:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(_pre[k])
        del _pre


def resolve_batch_size(requested: int, measured_max: int, accum_override: int):
    """Per-step batch and gradient-accumulation steps for the effective batch."""
    per_step = min(requested or measured_max, measured_max)
    if accum_override and accum_override > 0:
        accum = accum_override
    else:
        accum = max(1, int(np.ceil((requested or measured_max) / per_step)))
    return per_step, accum


# --------------------------------------------------------------------------- #
# Experiment lifecycle (immutability + crash recovery)
# --------------------------------------------------------------------------- #
class Experiment:
    def __init__(self, exp_id: str, device: str):
        self.exp_id = exp_id
        self.dir = EXPERIMENTS_DIR / exp_id
        self.ckpt_dir = self.dir / "checkpoints"
        self.log_dir = self.dir / "logs"
        self.device = device
        self.cfg: dict = {}
        self._log_fh = None

    def path(self, *parts) -> Path:
        return self.dir.joinpath(*parts)

    def _ckpt(self, name: str) -> Path:
        return self.ckpt_dir / name

    # -- logging ---------------------------------------------------------------
    def _ensure_log(self):
        if self._log_fh is None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.log_dir / "training.log", "a", encoding="utf-8")
        return self._log_fh

    def log(self, msg):
        print(msg, flush=True)
        fh = self._ensure_log()
        fh.write(msg + "\n")
        fh.flush()

    def close(self):
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    # -- creation / inspection ---------------------------------------------------
    def state(self) -> str:
        """describes the existing dir: empty/partial/active."""
        if not self.dir.exists():
            return "absent"
        if not any(self.dir.iterdir()):
            return "empty"
        if self.has_last_checkpoint():
            return "active"
        return "partial"

    def has_last_checkpoint(self) -> bool:
        return self._ckpt("checkpoint_last.pt").exists()

    def write_hashes(self):
        mh = sha256_file(MANIFEST_CSV) if MANIFEST_CSV.exists() else "missing"
        sh = sha256_file(SPLIT_JSON) if SPLIT_JSON.exists() else "missing"
        self.path("dataset_manifest_hash.txt").write_text(mh + "\n", encoding="utf-8")
        self.path("split_hash.txt").write_text(sh + "\n", encoding="utf-8")

    def verify_hashes(self):
        cfg_mh = self.cfg.get("manifest_sha256")
        cfg_sh = self.cfg.get("split_sha256")
        file_mh = self.path("dataset_manifest_hash.txt").read_text(encoding="utf-8").strip()
        file_sh = self.path("split_hash.txt").read_text(encoding="utf-8").strip()
        if cfg_mh and file_mh and cfg_mh != file_mh:
            raise SystemExit("manifest sha256 mismatch: config=%s file=%s" % (cfg_mh, file_mh))
        if cfg_sh and file_sh and cfg_sh != file_sh:
            raise SystemExit("split sha256 mismatch: config=%s file=%s" % (cfg_sh, file_sh))

    def create(self):
        if self.dir.exists() and any(self.dir.iterdir()):
            raise SystemExit("cannot create %s: dir not empty; use --resume or --new"
                             % self.dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_log()
        self.write_hashes()
        self.cfg["manifest_sha256"] = self.path("dataset_manifest_hash.txt").read_text().strip()
        self.cfg["split_sha256"] = self.path("split_hash.txt").read_text().strip()
        self.write_config()
        self.path("git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
        self.log("created immutable experiment: %s" % self.dir)

    def write_config(self):
        self.path("config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False),
                                            encoding="utf-8")

    def load_config(self):
        if not self.path("config.yaml").exists():
            raise SystemExit("missing %s for experiment %r" % (self.path("config.yaml"),
                                                               self.exp_id))
        self.cfg = yaml.safe_load(self.path("config.yaml").read_text(encoding="utf-8"))

    # -- checkpointing (atomic: tmp + replace) ----------------------------------
    def save_checkpoint(self, epoch: int, model, opt, sched, scaler, history,
                        best_val_dice: float, best_epoch: int, is_best: bool):
        payload = {
            "format": CHECKPOINT_FORMAT,
            "experiment_id": self.exp_id,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": (sched.state_dict() if sched is not None else None),
            "scaler_state_dict": (scaler.state_dict() if scaler is not None else None),
            "best_val_dice": best_val_dice,
            "best_epoch": best_epoch,
            "history": history,
            "config": self.cfg,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        for name in ("checkpoint_last.pt",):
            tmp = self._ckpt(name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(self._ckpt(name))
            if is_best and name == "checkpoint_last.pt":
                best_tmp = self._ckpt("checkpoint_best.pt.tmp")
                torch.save(payload, best_tmp)
                best_tmp.replace(self._ckpt("checkpoint_best.pt"))

    def load_checkpoint(self, name: str):
        ck = torch.load(self._ckpt(name), map_location=self.device, weights_only=False)
        if ck.get("format") != CHECKPOINT_FORMAT:
            raise SystemExit("unrecognized checkpoint format in %s" % name)
        if ck.get("experiment_id") != self.exp_id:
            raise SystemExit("checkpoint %s belongs to %r, not %r"
                             % (name, ck.get("experiment_id"), self.exp_id))
        return ck

    def probe_epoch(self) -> int:
        ck = torch.load(self._ckpt("checkpoint_last.pt"), map_location="cpu",
                        weights_only=False)
        return int(ck.get("epoch", -1))

    # -- metrics / history -------------------------------------------------------
    def append_history(self, row: dict):
        row = {k: row.get(k) for k in HISTORY_COLS}
        f = self.path("history.csv")
        new = not f.exists()
        with open(f, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=HISTORY_COLS)
            if new:
                w.writeheader()
            w.writerow(row)

    def read_history(self):
        f = self.path("history.csv")
        if not f.exists():
            return []
        with open(f, "r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def reconcile_history(self, checkpoint_epoch: int):
        """Drop trailing rows whose epoch exceeds the last fully-checkpointed one."""
        rows = self.read_history()
        keep = [r for r in rows if int(r["epoch"]) <= checkpoint_epoch]
        if len(keep) != len(rows):
            with open(self.path("history.csv"), "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=HISTORY_COLS)
                w.writeheader()
                w.writerows(keep)
            self.log("history.csv: dropped %d interrupted row(s) > epoch %d"
                     % (len(rows) - len(keep), checkpoint_epoch))

    def write_metrics(self, payload: dict):
        tmp = self.path("metrics.json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
        tmp.replace(self.path("metrics.json"))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_experiment(args, rows, split_map, split_data) -> Path:
    import faulthandler
    try:
        faulthandler.dump_traceback_later(15, repeat=True)
    except Exception:
        pass

    def boot(name: str, t_prev: float) -> float:
        t_now = time.time()
        exp_path = Path(getattr(args, "experiment", "?"))
        print("[BOOT %s] %.3fs (total %.3fs) -> %s"
              % (name, t_now - t_prev, t_now - exp_pathanchor_time, exp.path(""))
              if False else "[BOOT %s] %.3fs" % (name, t_now - t_prev))
        return t_now

    seed_all(args.seed)
    dev = device_info()

    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    val_rows = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    if args.tiny:
        train_rows = _pick_tiny_scenes(train_rows, args.tiny_scenes)
        # Tiny gate must not evaluate the full 386-scene VAL every epoch:
        # use a small deterministic VAL subset for the smoke gate. The official
        # VAL split file is untouched; full 386-scene VAL remains for real runs.
        val_rows = _pick_tiny_scenes(sorted(val_rows, key=lambda x: x.sample_id),
                                     args.tiny_val_scenes)
    if args.train_images > 0:
        train_rows = _pick_oil_positives(train_rows, args.train_images)

    exp = Experiment(args.experiment, dev["device"])
    state = exp.state()

    def fresh_cfg():
        pos_weight = _compute_pos_weight(train_rows) if args.pos_weight < 0.0 \
            else args.pos_weight
        if 0.0 < args.max_pos_weight < pos_weight:
            pos_weight = args.max_pos_weight
        return {
            "experiment_id": args.experiment,
            "dataset": "REAL_S1_V1", "stage": "tiny" if args.tiny else "train",
            "manifest": str(MANIFEST_CSV), "split_file": str(SPLIT_JSON),
            "split_strategy": split_data.get("split_strategy"),
            "tile": args.tile, "channels": "VV_VH", "normalization": "clip(-50,10)",
            "loss": "BCE+Dice", "optimizer": "AdamW", "lr": args.lr,
            "weight_decay": 1e-4,
            "model": {"name": "unet", "in_channels": 2, "base_features": args.base_features},
            "epochs": args.epochs, "seed": args.seed,
            "batch_size": args.batch_size, "grad_accumulation": args.accum,
            "amp": bool(args.amp and dev["device"] == "cuda"),
            "crops_per_image": args.crops, "augment_train": True,
            "positive_fraction": args.positive_fraction, "pos_weight": pos_weight,
            "train_images": len(train_rows),
            "sample_ids": [r.sample_id for r in train_rows],
            "scheduler": "constant" if args.constant_lr else "cosine", "device": dev,
        }

    if state in ("absent", "empty"):
        exp.cfg = fresh_cfg()
        exp.create()
        resume_ck = None
    elif state == "active":
        if args.new:
            raise SystemExit("checkpoint exists for %r; refusing --new (immutability)"
                             % args.experiment)
        if args.resume:
            resume_ck = exp.load_checkpoint("checkpoint_last.pt")
        else:
            ans = input("experiment %r has checkpoint at epoch %d. resume? [y/N] "
                        % (args.experiment, exp.probe_epoch()))
            if ans.strip().lower() not in ("y", "yes"):
                raise SystemExit("aborted; pass --resume to continue explicitly")
            resume_ck = exp.load_checkpoint("checkpoint_last.pt")
        exp.load_config()
        exp.verify_hashes()
        if args.epochs:
            exp.cfg["epochs"] = args.epochs
    elif state == "partial":
        if args.new:
            exp.log("partial experiment dir; --new rewrites sidecars (no checkpoints).")
            exp.cfg = fresh_cfg()
        else:
            raise SystemExit("experiment %r exists but has no checkpoint (partial). "
                             "Pass --new to restart it, or inspect the dir first."
                             % args.experiment)
        resume_ck = None
    else:
        raise SystemExit("unexpected experiment state")

    # --- validation gates -----------------------------------------------------
    rep = dataset_report(rows, split_map, split_data)
    exp.log("=== dataset validation report ===")
    summary = {k: v for k, v in rep.items() if k not in ("split", "missing_files")}
    summary["split_counts"] = {k: {"n": v["n_scenes"], "classes": v["classes"]}
                               for k, v in rep["split"].items()}
    summary["missing_files"] = len(rep["missing_files"])
    exp.log(json.dumps(summary, indent=2, sort_keys=True))
    for w in rep["warnings"]:
        exp.log("[WARN] " + w)
    for f in rep["failures"]:
        exp.log("[FAIL] " + f)
    if not rep["gate_passed"]:
        raise SystemExit("dataset gates FAILED:\n  " + "\n  ".join(rep["failures"]))

    torch.manual_seed(args.seed)
    model = build_model("unet", in_channels=2, num_classes=1,
                        base_features=exp.cfg["model"]["base_features"]).to(dev["device"])
    # measure_max_batch() runs forward/loss/backward + optimizer.step() on the
    # model it is given, which MUTATES weights. Snapshot now so the production
    # model starts training from identical initial weights after the probe.
    _pre_probe_weights = {k: v.detach().clone().to("cpu", copy=True)
                          for k, v in model.state_dict().items()}
    pos_weight = exp.cfg["pos_weight"]
    loss_fn = BCEWithDiceLoss(pos_weight=pos_weight).to(dev["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=exp.cfg["lr"], weight_decay=1e-4)
    use_amp = bool(exp.cfg.get("amp", False))
    scaler = GradScaler("cuda", enabled=use_amp)
    epochs_total = int(exp.cfg["epochs"])
    sched = None if args.constant_lr \
        else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_total))

    # --- batch sizing (fresh) vs preserved config (resume) ----------------------
    if state in ("absent", "empty") or (state == "partial" and args.new):
        measured = measure_max_batch(model, exp.cfg["tile"], dev["device"],
                                     max_batch=max(8, int(exp.cfg["batch_size"]) * 2))
        per_step, accum = resolve_batch_size(int(exp.cfg["batch_size"]), measured,
                                             int(exp.cfg["grad_accumulation"]))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(_pre_probe_weights[k])
        del _pre_probe_weights
        exp.cfg["batch_size"] = per_step
        exp.cfg["grad_accumulation"] = accum
        exp.cfg["effective_batch_size"] = per_step * accum
        exp.write_config()
    else:
        per_step = int(exp.cfg["batch_size"])
        accum = int(exp.cfg["grad_accumulation"])
        exp.cfg["effective_batch_size"] = per_step * accum

    exp.log("device=%s | batch_size=%d (per-step) | grad_accum=%d | effective=%d | amp=%s"
            % (dev["device"], per_step, accum, per_step * accum, use_amp))

    # --- resume state -----------------------------------------------------------
    history = []
    start_epoch = 1
    best_dice, best_epoch, patience = -1.0, 0, 0
    if resume_ck is not None:
        exp.reconcile_history(int(resume_ck["epoch"]))
        model.load_state_dict(resume_ck["model_state_dict"])
        opt.load_state_dict(resume_ck["optimizer_state_dict"])
        if sched is not None and (sched_st := resume_ck.get("scheduler_state_dict")):
            sched.load_state_dict(sched_st)
        if scaler_st := resume_ck.get("scaler_state_dict"):
            scaler.load_state_dict(scaler_st)
        start_epoch = int(resume_ck["epoch"]) + 1
        best_dice = float(resume_ck["best_val_dice"])
        best_epoch = int(resume_ck["best_epoch"])
        history = resume_ck["history"]
        patience = max(0, start_epoch - 1 - best_epoch)
        exp.log("RESUMED at epoch %d (best val dice=%.4f @epoch %d)"
                % (start_epoch, best_dice, best_epoch))
    elif state == "partial" and args.new:
        exp.log("NEW start at epoch 1 (rewrote sidecars)")
        exp.write_hashes()
        exp.cfg["manifest_sha256"] = exp.path("dataset_manifest_hash.txt").read_text().strip()
        exp.cfg["split_sha256"] = exp.path("split_hash.txt").read_text().strip()
        exp.cfg["device"] = dev
        exp.write_config()
        exp.path("git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")

    if args.tiny:
        sel = {r.sample_id: {"klass": r.klass,
                             "split": split_map.get(r.sample_id)}
               for r in train_rows}
        exp.path("sample_ids.json").write_text(
            json.dumps(sel, indent=2, sort_keys=True), encoding="utf-8")
        exp.log("tiny subset sample_ids recorded: %d rows" % len(train_rows))

    if args.diagnostic_npz_scan:
        return _run_npz_scan_diagnostic(
            train_rows, val_rows, split_map, cache_dir=None, args=args)

    ds = RealS1Dataset(train_rows, ["TRAIN"], split_map=split_map, augment=True,
                       crops_per_image=exp.cfg["crops_per_image"],
                       positive_fraction=float(exp.cfg["positive_fraction"]),
                       seed=args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=per_step, shuffle=True,
                                         num_workers=args.workers)

    if os.environ.get("MARINEX_CONSTRUCT_ONLY") == "1":
        print("\n[CONSTRUCT_ONLY] dataset items=%d  collected_cache=%s  "
              "loader workers=%d"
              % (len(ds.items), ds._collect_cache, loader.num_workers), flush=True)
        return exp.path("")

    if args.diagnostic_one_batch:
        return _run_one_batch_diagnostic(
            exp=exp, ds=ds, loader=loader, model=model, loss_fn=loss_fn,
            opt=opt, scaler=scaler, use_amp=use_amp, per_step=per_step,
            dev=dev, rows=train_rows, split_map=split_map)

    if args.diagnostic_train_then_eval:
        return _run_train_then_eval_diagnostic(
            exp=exp, loader=loader, model=model, loss_fn=loss_fn,
            opt=opt, scaler=scaler, use_amp=use_amp, per_step=per_step,
            dev=dev, rows=train_rows, split_map=split_map)

    t0 = time.time()
    for epoch in range(start_epoch, epochs_total + 1):
        model.train()
        tot, n = 0.0, 0
        tp, fp, fn = 0, 0, 0
        pos_px, tot_px = 0, 0
        t_ep = time.time()
        opt.zero_grad(set_to_none=True)
        micro = 0

        def step_opt():
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        for img, mask, _meta in loader:
            img = img.to(dev["device"])
            mask = mask.to(dev["device"])
            try:
                with autocast("cuda", enabled=use_amp):
                    logits = model(img)
                    loss = loss_fn(logits, mask) / accum
                scaler.scale(loss).backward()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:  # noqa: BLE001
                if isinstance(exc, RuntimeError) and "out of memory" not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                opt.zero_grad(set_to_none=True)
                exp.log("  [OOM-guard] skipped microbatch (empty_cache); "
                        "per_step=%d accum=%d" % (per_step, accum))
                micro = 0
                continue
            micro += 1
            tot += float(loss.item()) * accum * img.size(0)
            n += img.size(0)
            prob = torch.sigmoid(logits.detach().float())
            pred = (prob >= 0.5).float()
            tp += int((pred * mask).sum().item())
            fp += int((pred * (1 - mask)).sum().item())
            fn += int(((1 - pred) * mask).sum().item())
            pos_px += int(mask.sum().item())
            tot_px += int(mask.numel())
            if micro % accum == 0:
                step_opt()
                micro = 0
        if micro > 0:
            step_opt()
        if sched is not None:
            sched.step()

        tl = tot / max(n, 1)
        tiou = tp / max(tp + fp + fn, 1.0)
        tdice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        ep_s = round(time.time() - t_ep, 2)

        model.eval()
        val_res = evaluate_split(model, val_rows, split_map, ["VAL"],
                                 tile=exp.cfg["tile"], device=dev["device"])
        val_met = aggregate_metrics(val_res, 0.5)
        val_loss = _raster_loss(model, val_rows, split_map, dev["device"], exp.cfg["tile"])
        lr_now = float(opt.param_groups[0]["lr"])
        row = {
            "epoch": epoch, "train_loss": round(tl, 6), "train_iou": round(tiou, 6),
            "train_dice": round(tdice, 6), "val_loss": round(val_loss, 6),
            "val_iou": round(float(val_met["iou"]), 6),
            "val_dice": round(float(val_met["dice"]), 6),
            "val_precision": round(float(val_met["precision"]), 6),
            "val_recall": round(float(val_met["recall"]), 6),
            "val_fpr": round(float(val_met["false_positive_rate"]), 6),
            "val_fnr": round(float(val_met["false_negative_rate"]), 6),
            "val_pr_auc": round(float(val_met["pr_auc"]), 6),
            "val_roc_auc": round(float(val_met["roc_auc"]), 6),
            "lr": lr_now, "positive_fraction": (pos_px / tot_px) if tot_px else 0.0,
            "epoch_seconds": ep_s,
        }
        history.append(row)
        exp.append_history(row)

        improved = float(val_met["dice"]) > best_dice
        if improved:
            best_dice = float(val_met["dice"])
            best_epoch = epoch
            patience = 0
        else:
            patience += 1

        exp.save_checkpoint(epoch, model, opt, sched, scaler, history,
                            best_dice, best_epoch, is_best=improved)
        exp.write_metrics({
            "experiment_id": args.experiment, "config": exp.cfg,
            "hardware": dev, "git_commit": git_commit(), "git_dirty": git_dirty(),
            "dataset": rep,
            "best": {"epoch": best_epoch, "val_dice": best_dice},
            "epochs": history, "training_seconds": round(time.time() - t0, 1),
        })
        exp.log("  epoch %02d/%02d train_loss=%.4f train_iou=%.4f train_dice=%.4f "
                "val_dice=%.4f val_iou=%.4f [%.0fs] lr=%.2e"
                % (epoch, epochs_total, tl, tiou, tdice, val_met["dice"],
                   val_met["iou"], ep_s, lr_now))

        if args.patience and not args.tiny and patience >= args.patience:
            exp.log("  early stopping at epoch %d (patience %d)" % (epoch, args.patience))
            break

    # --- best model: VAL threshold scan + predictions ---------------------------
    best_ck = exp.load_checkpoint("checkpoint_best.pt")
    model.load_state_dict(best_ck["model_state_dict"])
    model.eval()
    best_epoch = int(best_ck["best_epoch"])
    best_dice = float(best_ck["best_val_dice"])
    val_res = evaluate_split(model, val_rows, split_map, ["VAL"],
                             tile=exp.cfg["tile"], device=dev["device"])
    scan = threshold_scan(val_res, [round(0.25 + 0.05 * i, 2) for i in range(11)])
    best_scan = max(scan, key=lambda m: m["dice"])
    torch.save({r["sample_id"]: {"probs": r["probs"], "targets": r["targets"],
                                 "klass": r["klass"]} for r in val_res},
               exp.path("val_predictions.pt"))
    _fig_training_curve(exp.dir, history)

    final = {
        "experiment_id": args.experiment,
        "best": {"epoch": best_epoch, "val_dice": best_dice,
                 "selected_threshold": best_scan["threshold"],
                 "global": {k: v for k, v in best_scan.items() if not isinstance(v, dict)},
                 "oil_only": best_scan.get("oil_only")},
        "threshold_scan": scan,
        "train_positive_pixels": rep["train_positive_pixels"],
        "training_seconds": round(time.time() - t0, 1),
        "checkpoint": str(exp.ckpt_dir / "checkpoint_best.pt"),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    exp.write_metrics({"experiment_id": args.experiment, "config": exp.cfg,
                       "hardware": dev, "git_commit": git_commit(), "git_dirty": git_dirty(),
                       "dataset": rep, "epochs": history, **final})
    exp.log("DONE in %.1fs | best val dice=%.4f @epoch %d | selected thr=%.2f"
            % (final["training_seconds"], best_dice, best_epoch,
               best_scan["threshold"]))
    exp.close()
    return exp.dir


def _run_npz_scan_diagnostic(train_rows, val_rows, split_map, cache_dir, args):
    """TEMP bounded diagnostic: replay the dataset-construction mask-decode
    scan in the production RealS1Dataset order (precompute_positive_origins),
    one row at a time, decoding through the production _load_pair() path, with
    a zipfile testzip/namelist inspection before each np.load.

    Prints index / sample_id / cache path / members+sizes / shape / dtype /
    finite status / elapsed, then stops at the first failed decode; a native
    access violation would make this process die with the LAST printed line
    identifying the offending row. Rows are walked in blocks of 16 in the
    exact production constructor order so any AV is found with block
    narrowing and reported. No GPU/model/epochs.
    """
    import faulthandler
    import gc
    import time as _time
    from zipfile import ZipFile

    def _res():
        try:
            import psutil
            p = psutil.Process()
            m = p.memory_info()
            h = p.num_handles() if hasattr(p, "num_handles") else -1
            return "rss_mb=%.1f handles=%d" % (m.rss / 1048576.0, h)
        except Exception as exc:  # noqa: BLE001
            return "res-unavailable: %r" % (exc,)

    faulthandler.dump_traceback_later(15, repeat=True)

    print("=== NPZ SCAN (dataset-construction precompute replay) ===")
    print("TRAIN rows=%d  VAL rows=%d  cache_dir=%s"
          % (len(train_rows), len(val_rows), cache_dir))
    print("production ordering: RealS1Dataset.__init__ iterates train_rows "
          "in the exact order given by main() (TRAIN subset of available_rows) "
          "and, when positive_fraction>0, np.loads each row's mask member.\n")

    # step 1: the exact first 16 rows for --tiny and for the production chain
    tiny16 = _pick_tiny_scenes(sorted(train_rows, key=lambda x: x.sample_id),
                               args.tiny_scenes)
    print("=== first 16 TRAIN rows: --tiny (deterministic) ===")
    for j, r in enumerate(tiny16[:16], 1):
        print("  %2d %s  klass=%s  path=%s" % (j, r.sample_id, r.klass,
                                               r.image_abs_path), flush=True)
    print("\n=== first 16 TRAIN rows: production chained diagnostic "
          "(constructor/dataset order) ===")
    for j, r in enumerate(train_rows[:16], 1):
        print("  %2d %s  klass=%s  path=%s" % (j, r.sample_id, r.klass,
                                               r.image_abs_path), flush=True)
    print("", flush=True)

    def _report(row, idx):
        path = str(row.image_abs_path)
        names_sizes = ""
        try:
            with ZipFile(path) as zf:
                bad = zf.testzip()
                names = zf.namelist()
                sizes = {n: (zf.getinfo(n).file_size, zf.getinfo(n).compress_size)
                         for n in names}
                names_sizes = "testzip=%r members=%s" % (bad, sizes)
        except Exception as exc:  # noqa: BLE001
            names_sizes = "zip-inspect-fail: %r" % (exc,)
        print("  [zip] %s" % names_sizes, flush=True)
        t0 = _time.time()
        img, mask = _load_pair(row)
        dt = _time.time() - t0
        if img is None:
            print("  row %d %s DECODE_FAIL status=FAIL elapsed=%.3fs\n"
                  "PER-ROW FAIL at %s" % (idx, row.sample_id, dt,
                                          row.sample_id), flush=True)
            return False
        i_nan = int(np.isnan(img).sum()) if img.size else 0
        i_inf = int(np.isinf(img).sum()) if img.size else 0
        m_nan = int(np.isnan(mask).sum()) if mask.size else 0
        print("  row %d %s img=%s dtype=%s finite(nan/inf)=%d/%d "
              "mask=%s dtype=%s mask_nan=%d elapsed=%.3fs"
              % (idx, row.sample_id, tuple(img.shape), img.dtype,
                 i_nan, i_inf, tuple(mask.shape), mask.dtype, m_nan, dt),
              flush=True)
        return True

    bad = None
    ok = 0
    block = 16
    dts = []
    for start in range(0, len(train_rows), block):
        chunk = train_rows[start:start + block]
        print("=== BLOCK %d-%d (row %d-%d / %d) === %s"
              % (start + 1, start + len(chunk), start + 1,
                 start + len(chunk), len(train_rows), _res()), flush=True)
        for j, row in enumerate(chunk):
            i = start + j
            print("[%4d/%4d] %s path=%s" % (i + 1, len(train_rows),
                                            row.sample_id, row.image_abs_path),
                  flush=True)
            t_i = _time.time()
            r_ok = _report(row, i)
            dts.append(_time.time() - t_i)
            if len(dts) > 8:
                dts.pop(0)
            if not r_ok:
                bad = row.sample_id
                break
            ok += 1
            if _time.time() - t_i > 0.5:
                print("  !! slow row %d dt=%.3fs recent8=%.3fs" % (
                    i, _time.time() - t_i, max(dts)), flush=True)
        if bad:
            break
        gc.collect()

    if bad:
        print("\nOFFENDING ROW IDENTIFIED: %s\n" % bad, flush=True)
        return 2
    print("\nall %d TRAIN rows decoded individually OK (no corrupt cache "
          "entry found via single-read path). STOP scan here.\n" % ok,
          flush=True)
    gc.collect()
    return 0


def _run_train_then_eval_diagnostic(exp, loader, model, loss_fn, opt, scaler,
                                    use_amp, per_step, dev, rows, split_map) -> Path:
    """CHAINED bounded diagnostic: ONE REAL training batch, then production
    evaluate_split on the SAME model instance at 1/2/8/16 TRAIN oil scenes.

    Reuses the production objects and code paths exactly (no new model, no
    checkpoint, no reconstruction): the model/optimizer/scaler/loss/loader come
    from `main` verbatim; evaluation goes through the module-level production
    `evaluate_split` (tile=256, CUDA) on the same instance immediately after the
    single optimizer.step, with faulthandler armed (dump_traceback_later(15,
    repeat=True), NEVER exit=True) and native crashes re-raised, never caught.

    Prints PHASE sections + per-call (wall / tiles / peak allocated VRAM /
    reserved / RSS / result shapes) and ends with exactly one of
    CHAINED_TEST = PASS | FAIL | INCONCLUSIVE. STOPS after diagnosis (no epochs,
    no tiny gate, no checkpoint, no validation gate).
    """
    import faulthandler
    import gc
    import json as _json
    from datetime import datetime, timezone
    from pathlib import Path

    try:
        import psutil
    except Exception:  # noqa: BLE001
        psutil = None

    diag_id = str(exp.cfg.get("experiment_id", "rt_chained_final"))
    diag_dir = Path("experiments/real_s1") / diag_id
    diag_dir.mkdir(parents=True, exist_ok=True)

    def mem_rss_mb() -> float:
        if psutil is not None:
            try:
                return round(psutil.Process().memory_info().rss / 1048576.0, 1)
            except Exception:  # noqa: BLE001
                pass
        return -1.0

    ev = {
        "diag_id": diag_id,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
        "use_amp": bool(use_amp),
        "per_step": per_step,
        "wall_seconds": 0.0,
        "stages_seconds": {},
        "eval_calls": [],
        "exit": "INCONCLUSIVE",
    }
    t_start = time.time()

    def stage(name: str) -> None:
        ev["stages_seconds"][name] = round(time.time() - t_stage, 3)
        print("  [%s] %.3fs rss_mb=%.1f"
              % (name, ev["stages_seconds"][name], mem_rss_mb()))

    print("device=%s torch=%s amp=%s\n" % (dev, torch.__version__, bool(use_amp)))
    faulthandler.dump_traceback_later(15, repeat=True)

    # ---- PHASE 1: ONE real training batch (production objects) -----------------
    print("=== CHAINED TRAIN STEP ===")
    t_stage = time.time()
    batch = next(iter(loader))
    stage("fetch_one_batch")
    imgs, masks = batch[0], batch[1]
    dev_id = dev["device"] if isinstance(dev, dict) else dev
    imgs = imgs.to(dev_id)
    masks = masks.to(dev_id)
    print("  imgs=%s masks=%s" % (tuple(imgs.shape), tuple(masks.shape)))

    t_stage = time.time()
    with torch.autocast("cuda", enabled=bool(use_amp)):
        logits = model(imgs)
    stage("forward")
    t_stage = time.time()
    loss = loss_fn(logits, masks)
    stage("loss")
    t_stage = time.time()
    scaler.scale(loss).backward()
    stage("backward")
    t_stage = time.time()
    scaler.step(opt)
    scaler.update()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    stage("optimizer_step")
    print("  loss=%.4f" % float(loss.item()))

    # ---- PHASE 3: parameter health (immediately after optimizer step) ----------
    print("\n=== SAME MODEL STATE ===")
    bad_nan = bad_inf = 0
    for name_p, p in model.named_parameters():
        if p.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            nan = bool(torch.isnan(p).any().item())
            inf = bool(torch.isinf(p).any().item())
            bad_nan += int(nan)
            bad_inf += int(inf)
    for name_b, b in model.named_buffers():
        if b.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            bad_nan += int(bool(torch.isnan(b).any().item()))
            bad_inf += int(bool(torch.isinf(b).any().item()))
    print("  params with NaN=%d  Inf=%d  amp=%s" % (bad_nan, bad_inf, bool(use_amp)))
    for name_p, p in list(model.named_parameters())[:6]:
        pf = p.float()
        print("  %-24s dtype=%s dev=%s min=%.3e max=%.3e "
              "mean=%.3e std=%.3e" % (name_p, p.dtype, p.device,
                                      float(pf.min()), float(pf.max()),
                                      float(pf.mean()), float(pf.std())))
    if torch.cuda.is_available():
        print("  CUDA alloc=%.1fMB reserved=%.1fMB peak=%.1fMB"
              % (torch.cuda.memory_allocated(0) / 1048576.0,
                 torch.cuda.memory_reserved(0) / 1048576.0,
                 torch.cuda.max_memory_allocated(0) / 1048576.0))

    # ---- PHASE 2: SAME instance -> production evaluate_split (1/2/8/16) --------
    pool = _pick_oil_positives(sorted(rows, key=lambda x: x.sample_id), 16)
    print("\nevaluate_split on SAME model instance (tile=256, TRAIN oil, "
          "uncached images)\nn=%d pool scenes=%d\n" % (len(pool), len(pool)))
    all_ok = True
    results_all = []
    for n_scenes in (1, 2, 8, 16):
        sels = pool[:n_scenes]
        t_call = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
        try:
            res = evaluate_split(model, sels, split_map, ["TRAIN"], tile=256,
                                 device=dev_id)
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            print("=== EVAL %d === status=CALL_EXCEPTION %r" % (n_scenes, exc))
            ev["eval_calls"].append({"n_scenes": n_scenes, "status": "EXCEPTION",
                                     "error": repr(exc)})
            break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall = round(time.time() - t_call, 3)
        peak = (round(torch.cuda.max_memory_allocated(0) / 1048576.0, 1)
                if torch.cuda.is_available() else 0.0)
        resv = (round(torch.cuda.memory_reserved(0) / 1048576.0, 1)
                if torch.cuda.is_available() else 0.0)
        shapes = [(tuple(r["probs"].shape), tuple(r["targets"].shape))
                  for r in res]
        print("=== EVAL %d === status=OK wall=%.2fs peak_vram=%.1fMB "
              "reserved=%.1fMB rss=%.1fMB n_tiles_ipc=%d"
              % (n_scenes, wall, peak, resv, mem_rss_mb(), sum(
                  (np.prod(s[0]) // (exp.cfg.get("tile", 256) ** 2))
                  for s in shapes if s[0])))
        for j, (s_d, s_t) in enumerate(shapes):
            print("   scene[%d] probs=%s targets=%s" % (j, s_d, s_t))
        ev["eval_calls"].append({"n_scenes": n_scenes, "status": "OK",
                                 "wall": wall, "peak_vram_mb": peak,
                                 "reserved_mb": resv, "n_results": len(res)})
        results_all.append((n_scenes, res))

    verdict = "PASS" if (all_ok and len(results_all) == 4) else \
        ("FAIL" if not all_ok else "INCONCLUSIVE")
    ev["exit"] = verdict
    ev["wall_seconds"] = round(time.time() - t_start, 3)
    print("\nCHAINED_TEST = %s" % verdict)

    try:
        (diag_dir / "runtimes_chained.json").write_text(
            _json.dumps(ev, indent=2, sort_keys=True), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print("[report-write-failed] %s" % exc)
    gc.collect()
    return diag_dir


def _run_one_batch_diagnostic(exp, ds, loader, model, loss_fn, opt, scaler,
                              use_amp, per_step, dev, rows, split_map) -> Path:
    """Bounded epoch-1 stall diagnostic: ONE batch, then STOP.

    Uses the exact objects the trainer already built (same dataset, loader,
    model, loss, opt, scaler, AMP flag, device) and runs exactly one:
    loader-fetch -> forward -> loss -> backward -> optimizer step, timing and
    printing each stage with a faulthandler dump armed (30s, repeat, no exit).
    Writes experiments/real_s1/<id>/RUNTIME_DIAGNOSIS.md + runtime_metrics.json,
    prints DIAGNOSTIC COMPLETE / DIAGNOSTIC HUNG, and returns WITHOUT training
    (no epochs, no checkpoints, no validation gate).
    """
    import faulthandler
    import gc
    diag_id = str(exp.cfg.get("experiment_id", "rt_diag_a1"))
    diag_dir = Path("experiments/real_s1") / diag_id
    diag_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    ev = {
        "diag_id": diag_id,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "note": "bounded single-batch diagnostic; NOT a training run; "
                "tiny gate needs the full 25-epoch tiny training",
        "stage_seconds": {},
        "paths": {},
        "sample_rows": [],
    }

    try:
        import psutil
    except Exception:
        psutil = None

    def mem_rss_mb() -> float:
        if psutil is not None:
            try:
                return round(psutil.Process().memory_info().rss / 1048576.0, 1)
            except Exception:
                pass
        return -1.0

    def stage(name: str) -> None:
        ev["stage_seconds"][name] = round(time.time() - t_stage, 3)
        print("  [%s] %.3fs  rss_mb=%.1f" % (name, ev["stage_seconds"][name],
                                             mem_rss_mb()))

    faulthandler.dump_traceback_later(30, repeat=True)

    # --- 1. data / cache audit ------------------------------------------------
    print("=== 1. data path audit ===")
    print("manifest rows=%d  cache_dir=..." % len(rows))
    for r in rows[:8]:
        p = Path(getattr(r, "image_abs_path", "") or "")
        is_npz = p.suffix == ".npz"
        ev["sample_rows"].append({"sample_id": getattr(r, "sample_id", ""),
                                  "klass": getattr(r, "klass", ""),
                                  "path": str(p), "kind": "npz" if is_npz else "tiff",
                                  "exists": p.exists(),
                                  "bytes": p.stat().st_size if p.exists() else -1})
        print("  %-28s %s exists=%s bytes=%s"
              % (ev["sample_rows"][-1]["sample_id"],
                 ev["sample_rows"][-1]["kind"],
                 ev["sample_rows"][-1]["exists"],
                 ev["sample_rows"][-1]["bytes"]))

    # --- 2. exact trainer fetch -------------------------------------------------
    print("\n=== 2. fetch ONE batch from the REAL loader ===")
    t_stage = time.time()
    iter_l = iter(loader)
    batch = next(iter_l)
    stage("fetch_one_batch")
    imgs, masks, metas = batch[0], batch[1], batch[2]
    print("  imgs=%s dtype=%s" % (tuple(imgs.shape), imgs.dtype))
    print("  masks=%s  metas=%d" % (tuple(masks.shape), len(metas)))
    dev_id = dev["device"]
    imgs = imgs.to(dev_id)
    masks = masks.to(dev_id)

    # --- 3. exact trainer forward (AMP path as configured) ---------------------
    print("\n=== 3. forward ===")
    t_stage = time.time()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    with torch.autocast("cuda", enabled=bool(use_amp)):
        logits = model(imgs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    stage("forward")

    # --- 4. loss ----------------------------------------------------------------
    t_stage = time.time()
    loss = loss_fn(logits, masks)
    stage("loss")
    print("  loss=%.4f" % float(loss.item()))

    # --- 5. backward ------------------------------------------------------------
    t_stage = time.time()
    scaler.scale(loss).backward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    stage("backward")

    # --- 6. optimizer step ------------------------------------------------------
    t_stage = time.time()
    scaler.step(opt)
    scaler.update()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    stage("optimizer_step")

    ev["wall_seconds"] = round(time.time() - t_start, 3)
    ev["complete"] = True
    print("\n=== DIAGNOSTIC COMPLETE in %.1fs ===" % ev["wall_seconds"])

    # --- report -----------------------------------------------------------------
    try:
        import json as _json
        (diag_dir / "runtime_metrics.json").write_text(
            _json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md = ["# RUNTIME_DIAGNOSIS.md", "",
              "- diag_id: `%s`  started: `%s`" % (ev["diag_id"], ev["started_utc"]),
              "- host=`%s`  torch=%s  cuda=%s  gpu=%s"
              % (ev["host"], ev["torch"], ev["cuda_available"], ev["gpu"]),
              "- wall_seconds=%.2f" % ev["wall_seconds"],
              "- stage_seconds:"]
        for k, v in ev["stage_seconds"].items():
            md.append("    - `%s`: %.3f" % (k, v))
        md += ["", "## sample rows", ""]
        for r in ev["sample_rows"]:
            md.append("- `%s` %s exists=%s bytes=%s"
                      % (r["sample_id"], r["kind"], r["exists"], r["bytes"]))
        md += ["", "## Interpretation", "",
               "Single-batch trace completed: the data path decodes, collates, "
               "and runs one full forward/loss/backward/optimizer step through "
               "the exact trainer objects. Any remaining epoch-1 stall is not in "
               "this pipeline; the tiny overfit gate still requires the actual "
               "25-epoch tiny training run."]
        (diag_dir / "RUNTIME_DIAGNOSIS.md").write_text(
            "\n".join(md) + "\n", encoding="utf-8")
        print("report ->", diag_dir / "RUNTIME_DIAGNOSIS.md")
    except Exception as exc:  # noqa: BLE001
        print("[report-write-failed] %s" % exc)

    gc.collect()
    return diag_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="resumable REAL_S1_V1 U-Net training")
    ap.add_argument("--experiment", required=True, help="id (dir experiments/real_s1/<id>/)")
    ap.add_argument("--tiny", action="store_true",
                    help="tiny overfit gate: 16 scenes / 25 epochs / 256 crops")
    ap.add_argument("--diagnostic-one-batch", action="store_true",
                    help="bounded single-batch stall diagnostic: build the exact "
                         "training objects, load ONE batch, one forward/loss/"
                         "backward/optimizer step with faulthandler armed and "
                         "each stage timed; write RUNTIME_DIAGNOSIS.md then STOP "
                         "(no epochs, no checkpoint, no validation gate)")
    ap.add_argument("--diagnostic-train-then-eval", action="store_true",
                    help="bounded PHASE1+PHASE2 diagnostic: ONE real training "
                         "batch (production objects), then evaluate the SAME "
                         "model instance through the production evaluate_split "
                         "on 1/2/8/16 TRAIN oil scenes, per-call wall/VRAM/RSS/"
                         "tiles; reports parameter NaN/Inf health; then STOP "
                         "(no epochs, no checkpoint, no validation gate)")
    ap.add_argument("--diagnostic-npz-scan", action="store_true",
                    help="TEMP bounded diagnostic: replay the dataset-"
                         "construction mask-decode scan (precompute path) over "
                         "TRAIN rows in the exact constructor order, one row at "
                         "a time, with zipfile testzip/namelist + sizes before "
                         "each np.load via production _load_pair; prints "
                         "index/sample_id/path/shape/dtype/finite/elapsed; "
                         "stops at first failure so a native AV's last stdout "
                         "line identifies the offending cache row; then STOP. "
                         "No GPU/model/epochs.")
    ap.add_argument("--resume", action="store_true", help="resume from checkpoint_last.pt")
    ap.add_argument("--new", action="store_true",
                    help="force-start (refuses if a checkpoint exists)")
    ap.add_argument("--epochs", type=int, default=0, help="0=default (25 tiny / 30 train)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16, help="requested effective batch")
    ap.add_argument("--accum", type=int, default=0,
                    help="gradient accumulation steps (0 = auto from measured batch)")
    ap.add_argument("--base-features", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=6, help="0 = disabled (tiny always full)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--crops", type=int, default=16, help="crops per image per epoch")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--positive-fraction", type=float, default=0.5)
    ap.add_argument("--pos-weight", type=float, default=-1.0,
                    help="-1=auto from TRAIN, 0=unweighted, >0 explicit")
    ap.add_argument("--max-pos-weight", type=float, default=0.0,
                    help="cap auto/explicit pos_weight (>0); 0 = uncapped")
    ap.add_argument("--constant-lr", action="store_true",
                    help="no LR schedule (constant lr); default cosine")
    ap.add_argument("--train-images", type=int, default=0,
                    help="0=all TRAIN; >0 first-N oil-positive TRAIN images (control)")
    ap.add_argument("--tiny-scenes", type=int, default=16)
    ap.add_argument("--tiny-val-scenes", type=int, default=8,
                    help="tiny gate uses a VAL subset of this many scenes "
                         "(official VAL split file is not modified)")
    ap.add_argument("--amp", action="store_true", default=True,
                    help="AMP autocast+GradScaler on CUDA (CPU no-op)")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    args = ap.parse_args()

    if not MANIFEST_CSV.exists():
        raise SystemExit("missing %s - run build_real_s1_manifest.py first" % MANIFEST_CSV)
    if not SPLIT_JSON.exists():
        raise SystemExit("missing %s - run split_real_s1.py first" % SPLIT_JSON)
    if args.epochs == 0:
        args.epochs = 25 if args.tiny else 30

    rows = available_rows(MANIFEST_CSV)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {}
    for split_name, sample_ids in split_data["splits"].items():
        for sid in sample_ids:
            split_map[sid] = split_name.upper()

    if not rows:
        raise SystemExit("no downloaded rows in %s - run fetch_real_s1.py first" % MANIFEST_CSV)

    train_experiment(args, rows, split_map, split_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())