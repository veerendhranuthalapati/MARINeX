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
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

from torch.amp import autocast, GradScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import hard_negatives, scene, storage
from ml.data.real.dataset import (RealS1Dataset, available_rows, load_npz_member,
                                  tile_coords, normalize_raster)
from ml.evaluation import real_s1_val
from ml.evaluation.metrics import compute_pixel_metrics
from ml.models.registry import build_model
from ml.models.research.modular_unet import ModularResearchUNet
from ml.utils.gpu_safety import (THERMAL_EXIT_CODE, GpuSafetyWatcher, ThermalEmergency,
                                 load_policy, read_gpu_temp_once)

MANIFEST_CSV = Path("data/manifests/REAL_S1_V1.csv")
SPLIT_JSON = Path("data/splits/real_s1_v1_split.json")
EXPERIMENTS_DIR = Path("experiments/real_s1")


def set_experiments_dir(root: Path) -> None:
    global EXPERIMENTS_DIR
    EXPERIMENTS_DIR = Path(root)
CHECKPOINT_FORMAT = "marinex_real_s1_experiment_v1"

HISTORY_COLS = ["epoch", "train_loss", "train_iou", "train_dice", "val_loss",
                "val_iou", "val_dice", "val_precision", "val_recall", "val_fpr",
                "val_fnr", "val_pr_auc", "val_roc_auc", "lr", "positive_fraction",
                "epoch_seconds", "gpu_temp_c", "gpu_power_w",
                # loss decomposition (A1 bookkeeping; logged for every dice_mode)
                "train_bce", "train_dice_positive", "train_dice_empty",
                # crop distribution actually drawn this epoch
                "empty_crop_fraction", "crops_hard_negative", "crops_lookalike",
                # full-VAL protocol (selection=full_val)
                "val_scenes", "val_ap_grid", "val_r_at_p70", "val_p70_threshold",
                "val_max_precision", "val_report_threshold", "val_oil_precision",
                "val_oil_recall", "val_no_oil_fpr", "val_lookalike_fpr", "val_object_f1",
                "selection_key", "val_seconds", "thermal_pauses", "thermal_paused_s"]


# --------------------------------------------------------------------------- #
# Loss / seeding / env
# --------------------------------------------------------------------------- #
DICE_MODES = ("per_sample", "positive_only")


def last_epoch_to_run(epochs_total: int, stop_after_epoch=None) -> int:
    """Final epoch of the run: ``stop_after_epoch`` if set, never beyond the
    schedule length. The cosine schedule itself always uses ``epochs_total``."""
    if not stop_after_epoch:
        return int(epochs_total)
    s = int(stop_after_epoch)
    if s < 1 or s > int(epochs_total):
        raise ValueError("stop_after_epoch %d outside 1..%d" % (s, epochs_total))
    return s


class BCEWithDiceLoss(nn.Module):
    """BCE (all crops, optional pos_weight) + soft Dice.

    With r_s = (2*I_s + eps) / (S_s + G_s + eps) per crop s of a batch of B:

    * ``per_sample`` (baseline, unchanged):  dice = 1 - (1/B) * sum_s r_s
      = (1/B) * sum_{s: G_s>0} (1 - r_s) + (1/B) * sum_{s: G_s=0} S_s/(S_s+eps).
      The empty-crop term is ~1 per empty crop with a ~1e-13 gradient.
    * ``positive_only`` (A1):  dice = (1/B) * sum_{s: G_s>0} (1 - r_s).
      Empty crops contribute exactly 0; normalised by the ORIGINAL batch size
      B, so the gradient w.r.t. every positive crop's logits is identical to
      ``per_sample`` (each r_s depends only on crop s). BCE is unchanged.

    ``self.last`` holds the detached components of the latest call
    (bce, dice_positive, dice_empty as batch means) for logging in any mode.
    """

    DICE_EPS = 1e-6

    def __init__(self, pos_weight: float = 0.0, dice_mode: str = "per_sample"):
        super().__init__()
        if dice_mode not in DICE_MODES:
            raise ValueError("dice_mode must be one of %s" % (DICE_MODES,))
        self.dice_mode = dice_mode
        if pos_weight and pos_weight > 0.0:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce = nn.BCEWithLogitsLoss()
        self.last = None

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(1, 2, 3)) + self.DICE_EPS
        den = (probs + targets).sum(dim=(1, 2, 3)) + self.DICE_EPS
        r = num / den
        batch = r.shape[0]
        positive = (targets.sum(dim=(1, 2, 3)) > 0).to(r.dtype)
        dice_pos = ((1.0 - r) * positive).sum() / batch
        if self.dice_mode == "per_sample":
            dice = 1.0 - r.mean()  # exact baseline expression
        else:
            dice = dice_pos
        with torch.no_grad():
            self.last = torch.stack([bce.detach().float(), dice_pos.detach().float(),
                                     ((1.0 - r.detach()) * (1.0 - positive)).sum().float() / batch])
        return bce + dice


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


def device_info(force: str = "auto") -> dict:
    force = (force or "auto").lower()
    cuda = torch.cuda.is_available() and force != "cpu"
    if force == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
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


# --------------------------------------------------------------------------- #
# Runtime diagnostics: stage tracking, GPU telemetry, watchdog, CUDA sync
# --------------------------------------------------------------------------- #
STAGES = ("data_load", "host_to_device", "forward", "loss", "backward",
          "optimizer_step", "validation", "checkpoint", "thermal_pause", "idle")


class TelemetryState:
    """Thread-safe shared runtime state for the telemetry monitor + watchdog.

    Updated by the training thread at stage boundaries; read by the monitor
    and watchdog threads. Holds the last nvidia-smi sample and rolling
    aggregates so a crash anywhere preserves the most recent evidence.
    """
    def __init__(self, exp_id: str):
        self.exp_id = exp_id
        self._lock = threading.Lock()
        self.epoch = 0
        self.global_step = 0
        self.batch = 0
        self.stage = "idle"
        self.last_progress_ts = time.time()          # bumped only on completed batch/epoch/checkpoint
        self.last_completed_epoch = 0
        self.last_completed_batch = 0
        self.last_completed_stage = "idle"
        self.last_checkpoint_ts = None               # wall time of last successful checkpoint write
        self.last_checkpoint_path = None
        # cpu process memory (monitor thread refreshes)
        self.cpu_rss_mb = None
        # gpu health from last nvidia-smi poll (monitor thread refreshes)
        self.gpu_temp = None
        self.gpu_util = None
        self.gpu_mem_used_mb = None
        self.gpu_mem_total_mb = None
        self.gpu_power_w = None
        self.gpu_healthy = False                     # telemetry available
        # rolling aggregates (monitor thread maintains)
        self.temp_min = None
        self.temp_max = None
        self.temp_sum = 0.0
        self.temp_n = 0
        self.power_max = None
        self.peak_vram_mb = None
        self.peak_rss_mb = None
        self.samples = 0
        self.telemetry_available = None             # None unknown | True | False
        # cuda memory snapshots taken by the TRAIN thread at stage boundaries
        self.cuda_alloc_mb = None
        self.cuda_reserved_mb = None
        self.cuda_alloc_peak_mb = 0.0
        self.cuda_reserved_peak_mb = 0.0
        # watchdog bookkeeping (monitor thread owns)
        self._watchdog_emit_ts = 0.0
        self.watchdog_last_idle_s = 0.0
        self.watchdog_events = 0
        self.watchdog_log_path = None

    # -- writes (trainer thread) ---------------------------------------------
    def set_stage(self, stage: str, epoch: int = None, global_step: int = None,
                  batch: int = None, bump_progress: bool = False,
                  completed: bool = False):
        if stage not in STAGES:
            stage = "idle"
        with self._lock:
            self.stage = stage
            self.last_completed_stage = stage
            if epoch is not None:
                self.epoch = epoch
                if completed:
                    self.last_completed_epoch = epoch
            if global_step is not None:
                self.global_step = global_step
            if batch is not None:
                self.batch = batch
                if completed:
                    self.last_completed_batch = batch
            if bump_progress or completed:
                self.last_progress_ts = time.time()

    def mark_checkpoint(self, path=None):
        with self._lock:
            self.last_checkpoint_ts = time.time()
            if path:
                self.last_checkpoint_path = str(path)
            self.last_progress_ts = self.last_checkpoint_ts

    def update_cuda_mem(self, alloc_mb=None, reserved_mb=None):
        """Trainer-thread snapshot of torch's own allocation accounting."""
        with self._lock:
            if alloc_mb is not None:
                self.cuda_alloc_mb = alloc_mb
                self.cuda_alloc_peak_mb = max(self.cuda_alloc_peak_mb, alloc_mb)
            if reserved_mb is not None:
                self.cuda_reserved_mb = reserved_mb
                self.cuda_reserved_peak_mb = max(self.cuda_reserved_peak_mb, reserved_mb)

    def mark_cpu_rss(self, mb):
        with self._lock:
            self.cpu_rss_mb = mb
            if mb is not None:
                self.peak_rss_mb = mb if self.peak_rss_mb is None else max(self.peak_rss_mb, mb)

    # -- reads ----------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            d = {"experiment": self.exp_id, "epoch": self.epoch,
                 "global_step": self.global_step, "batch": self.batch,
                 "stage": self.stage, "last_completed_epoch": self.last_completed_epoch,
                 "last_completed_batch": self.last_completed_batch,
                 "last_completed_stage": self.last_completed_stage,
                 "last_progress_ts": self.last_progress_ts,
                 "last_checkpoint_ts": self.last_checkpoint_ts,
                 "last_checkpoint_path": self.last_checkpoint_path,
                 "cpu_rss_mb": self.cpu_rss_mb, "gpu_temp": self.gpu_temp,
                 "gpu_util": self.gpu_util, "gpu_mem_used_mb": self.gpu_mem_used_mb,
                 "gpu_mem_total_mb": self.gpu_mem_total_mb, "gpu_power_w": self.gpu_power_w,
                 "gpu_healthy": self.gpu_healthy,
                 "temp_min": self.temp_min, "temp_max": self.temp_max,
                 "temp_avg": (self.temp_sum / self.temp_n) if self.temp_n else None,
                 "power_max": self.power_max, "peak_vram_mb": self.peak_vram_mb,
                 "peak_rss_mb": self.peak_rss_mb, "samples": self.samples,
                 "telemetry_available": self.telemetry_available,
                 "cuda_alloc_mb": self.cuda_alloc_mb, "cuda_reserved_mb": self.cuda_reserved_mb,
                 "cuda_alloc_peak_mb": self.cuda_alloc_peak_mb,
                 "cuda_reserved_peak_mb": self.cuda_reserved_peak_mb,
                 "watchdog_events": self.watchdog_events}
            return d

    def idle_seconds(self) -> float:
        with self._lock:
            return time.time() - self.last_progress_ts


class GPUTelemetryMonitor(threading.Thread):
    """Isolated background GPU-health sampler + non-killing watchdog.

    Polls nvidia-smi every `interval_s` seconds (daemon thread; a failure of
    nvidia-smi/subprocess/psutil can NEVER crash training -- everything is
    caught and logged as `telemetry unavailable`). Writes one JSON object per
    line to `logs/gpu_health.jsonl`. Also periodically emits a non-killing
    watchdog event if training has not progressed within `watchdog_timeout_s`.
    """
    def __init__(self, exp_id: str, log_dir, interval_s: float = 5.0,
                 watchdog_timeout_s: float = 0.0, watchdog_repeat_s: float = 60.0):
        super().__init__(name="marinex-gpu-telemetry", daemon=True)
        self.exp_id = exp_id
        self.log_dir = Path(log_dir)
        self.interval = max(0.5, float(interval_s))
        self.watchdog_timeout = float(watchdog_timeout_s)
        self.watchdog_repeat = max(5.0, float(watchdog_repeat_s))
        self.jsonl_path = self.log_dir / "gpu_health.jsonl"
        self._stop = threading.Event()
        self.state = TelemetryState(exp_id)
        self._last_sample = None
        self._smi_missing_reported = False

    def run(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        while not self._stop.is_set():
            t0 = time.time()
            try:
                self._sample_once()
            except Exception:  # noqa: BLE001 -- telemetry must never crash training
                self._emit_unavailable("telemetry_loop_error")
            if self.watchdog_timeout > 0:
                try:
                    self._watchdog_check()
                except Exception:  # noqa: BLE001
                    pass
            elapsed = time.time() - t0
            self._stop.wait(max(0.0, self.interval - elapsed))

    def stop(self):
        self._stop.set()

    # ---- internals ----------------------------------------------------------
    def _smi_query(self):
        """nvidia-smi one-shot; returns (temp, util%, mem_used_mb, mem_total_mb, power_w) or None."""
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,"
                 "memory.used,memory.total,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            if out.returncode != 0 or not out.stdout.strip():
                return None
            parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
            if len(parts) != 5:
                return None
            return (float(parts[0]), float(parts[1]), float(parts[2]),
                    float(parts[3]), float(parts[4]))
        except Exception:  # noqa: BLE001
            return None

    def _rss_mb(self):
        try:
            import psutil
            return round(psutil.Process().memory_info().rss / 1048576.0, 1)
        except Exception:  # noqa: BLE001
            return None

    def _emit_unavailable(self, reason: str):
        self.state.telemetry_available = False
        if not self._smi_missing_reported:
            self._smi_missing_reported = True
            line = {"timestamp": datetime.now(timezone.utc).isoformat(),
                    "experiment": self.exp_id, "event": "telemetry_unavailable",
                    "reason": reason}
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
                fh.flush()

    def _sample_once(self):
        smi = self._smi_query()
        rss = self._rss_mb()
        now_ts = datetime.now(timezone.utc).isoformat()
        if smi is None:
            self._emit_unavailable("nvidia_smi_unavailable")
            row = {"timestamp": now_ts, "experiment": self.exp_id,
                   "stage": self.state.stage, "epoch": self.state.epoch,
                   "global_step": self.state.global_step, "batch": self.state.batch,
                   "temperature_c": None, "utilization_pct": None,
                   "memory_used_mb": None, "memory_total_mb": None,
                   "power_w": None, "cpu_rss_mb": rss,
                   "cuda_alloc_mb": self.state.cuda_alloc_mb,
                   "cuda_reserved_mb": self.state.cuda_reserved_mb,
                   "cuda_alloc_peak_mb": self.state.cuda_alloc_peak_mb,
                   "cuda_reserved_peak_mb": self.state.cuda_reserved_peak_mb,
                   "event": "sample"}
            self.state.gpu_healthy = False
        else:
            temp, util, mem_used, mem_total, power = smi
            self.state.gpu_healthy = True
            self.state.telemetry_available = True
            with self.state._lock:
                self.state.gpu_temp = temp
                self.state.gpu_util = util
                self.state.gpu_mem_used_mb = mem_used
                self.state.gpu_mem_total_mb = mem_total
                self.state.gpu_power_w = power
                self.state.temp_min = temp if self.state.temp_min is None else min(self.state.temp_min, temp)
                self.state.temp_max = temp if self.state.temp_max is None else max(self.state.temp_max, temp)
                self.state.temp_sum += temp
                self.state.temp_n += 1
                self.state.power_max = power if self.state.power_max is None else max(self.state.power_max, power)
                self.state.peak_vram_mb = (mem_used if self.state.peak_vram_mb is None
                                           else max(self.state.peak_vram_mb, mem_used))
                self.state.samples += 1
            self.state.mark_cpu_rss(rss)
            row = {"timestamp": now_ts, "experiment": self.exp_id,
                   "stage": self.state.stage, "epoch": self.state.epoch,
                   "global_step": self.state.global_step, "batch": self.state.batch,
                   "temperature_c": temp, "utilization_pct": util,
                   "memory_used_mb": mem_used, "memory_total_mb": mem_total,
                   "power_w": power, "cpu_rss_mb": rss,
                   "cuda_alloc_mb": self.state.cuda_alloc_mb,
                   "cuda_reserved_mb": self.state.cuda_reserved_mb,
                   "cuda_alloc_peak_mb": self.state.cuda_alloc_peak_mb,
                   "cuda_reserved_peak_mb": self.state.cuda_reserved_peak_mb,
                   "event": "sample"}
        self._last_sample = row
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()

    def _watchdog_check(self):
        idle = self.state.idle_seconds()
        now = time.time()
        if idle >= self.watchdog_timeout and now - self.state._watchdog_emit_ts >= self.watchdog_repeat:
            self.state._watchdog_emit_ts = now
            self.state.watchdog_last_idle_s = idle
            self.state.watchdog_events += 1
            snap = self.state.snapshot()
            line = {"timestamp": datetime.now(timezone.utc).isoformat(),
                    "experiment": self.exp_id, "event": "watchdog_no_progress",
                    "idle_s": round(idle, 1),
                    "epoch": snap["epoch"], "global_step": snap["global_step"],
                    "batch": snap["batch"], "stage": snap["stage"],
                    "last_completed_epoch": snap["last_completed_epoch"],
                    "last_completed_batch": snap["last_completed_batch"],
                    "last_completed_stage": snap["last_completed_stage"],
                    "last_checkpoint_path": snap["last_checkpoint_path"],
                    "last_checkpoint_ts": snap["last_checkpoint_ts"],
                    "temperature_c": snap["gpu_temp"], "power_w": snap["gpu_power_w"],
                    "gpu_mem_used_mb": snap["gpu_mem_used_mb"],
                    "gpu_mem_total_mb": snap["gpu_mem_total_mb"],
                    "cpu_rss_mb": snap["cpu_rss_mb"],
                    "cuda_alloc_mb": snap["cuda_alloc_mb"],
                    "cuda_reserved_mb": snap["cuda_reserved_mb"],
                    "action": "diagnose-only",
                    "note": "watchdog NEVER terminates training"}
            if self.state.watchdog_log_path:
                wk_path = Path(self.state.watchdog_log_path)
            else:
                wk_path = self.log_dir / "watchdog.jsonl"
                self.state.watchdog_log_path = str(wk_path)
            wk_path.parent.mkdir(parents=True, exist_ok=True)
            with open(wk_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
                fh.flush()


def handle_cuda_sync_failure(exp, telemetry: TelemetryState, stage: str,
                             epoch: int = None, global_step: int = None,
                             batch: int = None, exc: BaseException = None):
    """Log a CUDA sync/diagnostic failure then RE-RAISE the original error.

    The purpose of --cuda-diagnostics is to surface asynchronous CUDA errors
    at the exact stage that caused them. We record evidence (epoch/batch/
    global_step/stage/exception/health snapshot/memory) and then propagate the
    exception -- never silently continue.
    """
    snap = telemetry.snapshot() if telemetry is not None else {}
    line = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": exp.path(""), "event": "cuda_sync_failure",
        "stage": stage, "epoch": epoch, "global_step": global_step, "batch": batch,
        "exception": repr(exc),
        "gpu_temp": snap.get("gpu_temp"), "gpu_power_w": snap.get("gpu_power_w"),
        "gpu_mem_used_mb": snap.get("gpu_mem_used_mb"),
        "gpu_mem_total_mb": snap.get("gpu_mem_total_mb"),
        "cuda_alloc_mb": snap.get("cuda_alloc_mb"),
        "cuda_reserved_mb": snap.get("cuda_reserved_mb"),
        "cuda_alloc_peak_mb": snap.get("cuda_alloc_peak_mb"),
        "cuda_reserved_peak_mb": snap.get("cuda_reserved_peak_mb"),
        "cpu_rss_mb": snap.get("cpu_rss_mb"),
    }
    try:
        d = Path(exp.path("")) / "logs"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "cuda_faults.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
            fh.flush()
        exp.log("[CUDA-DIAG] stage=%s epoch=%s batch=%s gstep=%s -> %r"
                % (stage, epoch, batch, global_step, exc))
    except Exception:  # noqa: BLE001 -- the report write must not mask the original error
        pass
    raise exc


def temp_summary_line(telemetry: TelemetryState) -> str:
    snap = telemetry.snapshot() if telemetry is not None else {}
    return ("temp min/max/avg=%s/%s/%s C  peak_power=%sW  peak_vram=%sMB  "
            "peak_rss=%sMB  cuda_alloc_peak=%sMB  cuda_reserved_peak=%sMB"
            % (snap.get("temp_min"), snap.get("temp_max"), snap.get("temp_avg"),
               snap.get("power_max"), snap.get("peak_vram_mb"),
               snap.get("peak_rss_mb"), snap.get("cuda_alloc_peak_mb"),
               snap.get("cuda_reserved_peak_mb")))


def classify_failure(telemetry: TelemetryState, cuda_exc_captured: bool,
                     watchdog_fired: bool, traceback_captured: bool) -> str:
    """Evidence-only classification: CONFIRMED | EVIDENCE_SUGGESTS | UNRESOLVED."""
    if cuda_exc_captured:
        return "CONFIRMED"
    if telemetry is not None and telemetry.temp_max is not None:
        if telemetry.temp_max >= 87.0:
            return "EVIDENCE_SUGGESTS (max GPU temp %.0f C approaching hardware limit; not proven)"
        if telemetry.peak_vram_mb and telemetry.gpu_mem_total_mb:
            if telemetry.peak_vram_mb > 0.92 * telemetry.gpu_mem_total_mb:
                return ("EVIDENCE_SUGGESTS (peak VRAM %.0f/%.0f MB near capacity → possible OOM)"
                        % (telemetry.peak_vram_mb, telemetry.gpu_mem_total_mb))
    if watchdog_fired:
        return "EVIDENCE_SUGGESTS (watchdog observed a stall but policies do not terminate)"
    if not traceback_captured:
        return "UNRESOLVED"
    return "UNRESOLVED"


def write_crash_sidecar(exp_id: str, exc: BaseException, tb_text: str):
    """Evidence sidecar for a Python-raised training crash (native access
    violations kill the process without reaching here -- their evidence lives
    in the flushed gpu_health.jsonl / watchdog.jsonl)."""
    d = EXPERIMENTS_DIR / exp_id / "logs"
    try:
        d.mkdir(parents=True, exist_ok=True)
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "experiment": exp_id,
            "event": "runtime_crash",
            "exception_repr": repr(exc),
            "exception_type": type(exc).__name__,
            "traceback": tb_text.splitlines()[-40:],
            "classification": "UNRESOLVED (evidence in gpu_health.jsonl / "
                              "watchdog.jsonl / training.log)",
        }
        with open(d / "runtime_crash.json", "w", encoding="utf-8") as fh:
            json.dump(line, fh, indent=2)
    except Exception:  # noqa: BLE001
        pass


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
# Opt-in scene-norm reference. None keeps the historical clip-only path.
_SCENE_NORM_REF = None
_SCENE_NORM_CACHE = None


def _load_raw_pair(r):
    """Load the cached raster and mask with no normalization."""
    import tifffile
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
    return img, mask


def _load_pair(r):
    try:
        img, mask = _load_raw_pair(r)
        if _SCENE_NORM_REF is not None:
            from ml.data.real.scene_norm import normalize_crop, normalize_scene
            sid = getattr(r, "sample_id", None)
            if _SCENE_NORM_CACHE is not None and sid in _SCENE_NORM_CACHE:
                entry = _SCENE_NORM_CACHE[sid]
                img = normalize_crop(
                    img,
                    (float(entry["scene_median_ch0"]), float(entry["scene_median_ch1"])),
                    _SCENE_NORM_REF,
                )
            else:
                img, _medians, _inv = normalize_scene(img, _SCENE_NORM_REF)
            return img, mask
        return normalize_raster(img), mask
    except Exception:  # noqa: BLE001
        return None, None


def make_safety_watcher(args, telemetry: "TelemetryState", log, device: str,
                        log_dir=None, _reader=None, _sleep=None, stop_path=None):
    """CUDA thermal latch via ``ml.training.thermal_guard.ThermalGuard``.

    Uses ``thermal_guard`` YAML (B0 defaults 86/80/95 with 3-poll hysteresis).
    CLI ``--thermal-*`` flags may only tighten thresholds. Legacy
    ``GpuSafetyWatcher`` is retained for non-training utilities only.
    """
    if device != "cuda":
        return None
    from ml.training.thermal_guard import ThermalGuard, merge_thermal_guard_config

    tg_section = getattr(args, "_thermal_guard_yaml", None)
    tg_cfg = merge_thermal_guard_config(
        tg_section,
        pause_c=args.thermal_pause_c,
        resume_c=args.thermal_resume_c,
        emergency_c=args.thermal_emergency_c,
    )
    if not tg_cfg.enabled:
        return None

    class _PolicyShim:
        step_extra_cooldown_ms_per_c = 0.0
        step_extra_cooldown_soft_c = 0.0

    guard = ThermalGuard(
        tg_cfg,
        Path(log_dir or "."),
        log,
        reader=_reader,
        require_sensor=_reader is None,
    )
    guard.policy = _PolicyShim()
    guard.policy.pause_c = tg_cfg.pause_temperature_c
    guard.policy.resume_c = tg_cfg.resume_temperature_c
    guard.policy.emergency_stop_c = tg_cfg.hard_stop_temperature_c

    _orig_gate = guard.gate

    def gate_with_stop():
        if stop_path is not None and Path(stop_path).is_file():
            raise SystemExit(85)
        _orig_gate()
        if telemetry is not None and guard.stats().get("latched"):
            telemetry.set_stage("thermal_pause")

    guard.gate = gate_with_stop  # type: ignore[method-assign]
    guard.check = gate_with_stop  # type: ignore[method-assign]
    if _reader is None:
        guard.start(run_preflight=True)
    else:
        guard._preflight = {"simulated": True, "backend": guard.backend}
    return guard


def _val_loss_from_probs(probs: np.ndarray, targets: np.ndarray, tile: int,
                         dice_mode: str) -> Tuple[float, int]:
    """Diagnostic VAL loss per 256-tile from stitched probabilities (no second
    GPU pass): unweighted BCE on probs clamped to [1e-7, 1-1e-7] + the tile's
    Dice term under ``dice_mode``. Not used for selection; not comparable with
    the logit-based val_loss of runs before full_val."""
    eps = BCEWithDiceLoss.DICE_EPS
    tot, n = 0.0, 0
    for (y1, y2, x1, x2) in tile_coords(targets.shape[0], targets.shape[1], tile):
        p = np.clip(probs[y1:y2, x1:x2].astype(np.float64), 1e-7, 1 - 1e-7)
        g = (targets[y1:y2, x1:x2] > 0).astype(np.float64)
        bce = float(-(g * np.log(p) + (1 - g) * np.log1p(-p)).mean())
        G = g.sum()
        r = (2.0 * (p * g).sum() + eps) / (p.sum() + G + eps)
        dice = (1.0 - r) if (dice_mode == "per_sample" or G > 0) else 0.0
        tot += bce + dice
        n += 1
    return tot, n


def full_val_evaluate(model: nn.Module, val_rows, split_map, *, tile: int, device: str,
                      eval_pacing: dict, telemetry=None, throttle=None, dice_mode="per_sample",
                      partial_path: Path = None, log=print, expected_scenes: int = None):
    """Evaluate EVERY VAL scene (streaming; counts only, no prob rasters).

    Returns (table, val_loss, seconds). ``partial_path`` (jsonl) makes the
    pass resumable after a hard stop: scenes already recorded are skipped
    (weights are fixed, so records are deterministic). Any scene that fails
    to load is a hard error -- selection must use the complete split.
    """
    rows = sorted(val_rows, key=lambda r: r.sample_id)
    if expected_scenes is not None and len(rows) != expected_scenes:
        raise SystemExit("full VAL needs %d scenes, got %d" % (expected_scenes, len(rows)))
    done = real_s1_val.read_partial(partial_path) if partial_path else {}
    if done:
        log("  [val] resuming full-VAL pass: %d/%d scenes already recorded" % (len(done), len(rows)))
    loss_tot, loss_n = 0.0, 0
    t0 = time.time()
    for k, r in enumerate(rows):
        heartbeat = getattr(telemetry, "campaign_heartbeat", None)
        if heartbeat:
            if (heartbeat.path.parent / "STOP").exists():
                raise SystemExit(85)
            heartbeat.update(scenes_done=k)
        if r.sample_id in done and "val_loss_sum" in done[r.sample_id]:
            loss_tot += done[r.sample_id]["val_loss_sum"]
            loss_n += done[r.sample_id]["val_loss_n"]
            continue
        res = evaluate_split(model, [r], split_map, ["VAL"], tile=tile, device=device,
                             chunk_size=eval_pacing["chunk_size"],
                             sync_every=eval_pacing["sync_every"],
                             cooldown_s=eval_pacing["cooldown_s"],
                             telemetry=telemetry, throttle=throttle)
        if not res:
            raise SystemExit("VAL scene %s failed to load; full-VAL selection aborted" % r.sample_id)
        rec = real_s1_val.scene_record(r.sample_id, r.klass, res[0]["probs"], res[0]["targets"])
        ls, ln = _val_loss_from_probs(res[0]["probs"], res[0]["targets"], tile, dice_mode)
        rec["val_loss_sum"], rec["val_loss_n"] = ls, ln
        loss_tot, loss_n = loss_tot + ls, loss_n + ln
        done[r.sample_id] = rec
        if partial_path:
            real_s1_val.append_partial(partial_path, rec)
        if (k + 1) % 25 == 0:
            log("  [val] %d/%d scenes  %.0fs" % (k + 1, len(rows), time.time() - t0))
    recs = [done[r.sample_id] for r in rows]
    return real_s1_val.table_from_records(recs), loss_tot / max(loss_n, 1), time.time() - t0


@torch.no_grad()
def evaluate_split(model: nn.Module, rows, split_map, splits, tile=256, device="cpu",
                   chunk_size: int = 8, sync_every: int = 4, cooldown_s: float = 0.0,
                   telemetry: TelemetryState = None, throttle=None):
    """Full-coverage raster tiling; returns stitched probs + targets per image.

    chunk_size / sync_every / cooldown_s DO NOT change the math -- tiling,
    stitched outputs and predictions are identical to chunk_size=16 with no
    syncs. They are purely execution-pacing knobs to de-stress the GPU during
    validation under CUDA-stability investigation. cooldown applies after each
    chunk. sync_every>0 calls ``torch.cuda.synchronize()`` every N chunks
    (single/dual GPU only), surfacing async errors earlier.
    """
    samples = [r for r in rows if split_map.get(r.sample_id) in splits]
    results = []
    if chunk_size < 1:
        chunk_size = 16
    for gi, r in enumerate(sorted(samples, key=lambda x: x.sample_id)):
        img, mask = _load_pair(r)
        if img is None:
            continue
        probs = np.zeros(mask.shape, dtype=np.float32)
        coords = tile_coords(mask.shape[0], mask.shape[1], tile)
        for i in range(0, len(coords), chunk_size):
            chunk = coords[i:i + chunk_size]
            if telemetry is not None:
                telemetry.set_stage("validation", epoch=None, global_step=None,
                                    batch=gi,
                                    bump_progress=False)
                if device != "cpu":
                    try:
                        telemetry.update_cuda_mem(round(torch.cuda.memory_allocated() / 1048576.0, 1),
                                                  round(torch.cuda.memory_reserved() / 1048576.0, 1))
                    except Exception:  # noqa: BLE001
                        pass
            tiles = torch.stack([
                torch.from_numpy(img[y1:y2, x1:x2]).permute(2, 0, 1).float()
                for (y1, y2, x1, x2) in chunk
            ]).to(device)
            logits = model(tiles)
            batch_probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            for (y1, y2, x1, x2), p in zip(chunk, batch_probs):
                probs[y1:y2, x1:x2] = p
            if sync_every and sync_every > 0 and (i // chunk_size) % sync_every == 0:
                if device != "cpu":
                    torch.cuda.synchronize()
            if cooldown_s and cooldown_s > 0.0:
                time.sleep(cooldown_s)
            if throttle is not None:
                throttle()
        results.append({"sample_id": r.sample_id, "klass": r.klass,
                        "probs": probs, "targets": mask})
    return results


@torch.no_grad()
def _raster_loss(model: nn.Module, rows, split_map, device="cpu", tile: int = 256,
                 cooldown_s: float = 0.0, telemetry: TelemetryState = None,
                 throttle=None) -> float:
    loss_fn = BCEWithDiceLoss()
    tot, n = 0.0, 0
    for r in rows:
        img, mask = _load_pair(r)
        if img is None:
            continue
        for (y1, y2, x1, x2) in tile_coords(mask.shape[0], mask.shape[1], tile):
            if telemetry is not None:
                telemetry.set_stage("validation", epoch=None, global_step=None,
                                    batch=0, bump_progress=False)
            t = torch.from_numpy(img[y1:y2, x1:x2]).permute(2, 0, 1).float().unsqueeze(0).to(device)
            m = torch.from_numpy(mask[y1:y2, x1:x2]).float().unsqueeze(0).unsqueeze(0).to(device)
            tot += loss_fn(model(t), m).item()
            n += 1
            if cooldown_s and cooldown_s > 0.0:
                time.sleep(cooldown_s)
            if throttle is not None:
                throttle()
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


def _pick_val_subset(rows, n: int):
    """Deterministic class-stratified VAL cap (no decode; manifest stats only).

    Allocates n proportionally to the VAL class mix (largest-remainder), then
    takes evenly spaced rows from each class's sample_id-sorted list so the
    subset spans many parent scenes. Oil rows with recorded positive pixels are
    preferred so the capped VAL always contains foreground (a sorted-prefix cap
    selected 48 all-negative scenes -> val_dice identically 0).
    """
    rows = sorted(rows, key=lambda x: x.sample_id)
    if n <= 0 or n >= len(rows):
        return rows
    by_cls: dict = {}
    for r in rows:
        by_cls.setdefault(r.klass, []).append(r)
    if "oil" in by_cls:
        oil = by_cls["oil"]
        pos = [r for r in oil if (r.positive_pixels or 0) > 0]
        by_cls["oil"] = pos + [r for r in oil if r not in pos] if pos else oil
    total = len(rows)
    quota = {k: n * len(v) / total for k, v in by_cls.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    out = []
    for k in sorted(by_cls):
        src, m = by_cls[k], min(alloc[k], len(by_cls[k]))
        if k == "oil":
            pos = [r for r in src if (r.positive_pixels or 0) > 0] or src
            src = pos if len(pos) >= m else src
        step = len(src) / float(m) if m else 0
        out.extend(src[int(i * step)] for i in range(m))
    return sorted(out, key=lambda x: x.sample_id)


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
            w = int(r.width) if r.width not in (None, "") else 0
            h = int(r.height) if r.height not in (None, "") else 0
            tn += w * h - n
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
            w = int(r.width) if r.width not in (None, "") else 0
            h = int(r.height) if r.height not in (None, "") else 0
            tn += w * h - n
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
def verify_approved_cuda_batch(
    model,
    tile: int,
    device: str,
    batch: int,
    *,
    min_free_mb: float = 500.0,
) -> dict:
    """One forward/backward at the approved batch; restore weights+RNG; record headroom."""
    from ml.training.campaign_rng import capture_rng_state, restore_rng_state

    if device == "cpu":
        return {"batch": batch, "cuda_skipped": True, "free_mb_min": None}
    pol = load_policy()
    t0 = read_gpu_temp_once()
    if t0 is None:
        raise SystemExit("campaign_v2 batch verify refused: temperature unavailable")
    if t0 >= pol.pause_c:
        raise SystemExit(
            "campaign_v2 batch verify refused: GPU %.0fC >= pause %.0fC" % (t0, pol.pause_c)
        )
    rng = capture_rng_state()
    _pre = {k: v.detach().clone().to("cpu", copy=True) for k, v in model.state_dict().items()}
    free0 = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    model.train()
    try:
        x = torch.randn(batch, 2, tile, tile, device=device)
        y = torch.zeros(batch, 1, tile, tile, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        loss = BCEWithDiceLoss()(model(x), y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t1 = read_gpu_temp_once()
        if t1 is None or t1 >= pol.pause_c:
            raise ThermalEmergency("fixed-batch probe lost thermal headroom")
        free1 = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        headroom = float(min(free0, free1))
        if headroom < min_free_mb:
            raise SystemExit(
                "campaign_v2: CUDA free memory %.1f MiB < required %.1f MiB at batch %d"
                % (headroom, min_free_mb, batch)
            )
        return {"batch": batch, "free_mb_headroom": round(headroom, 1), "min_required_mb": min_free_mb}
    finally:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(_pre[k])
        del _pre
        restore_rng_state(rng)
        torch.cuda.empty_cache()


def measure_max_batch(model, tile: int, device: str, max_batch: int = 64,
                      trials: int = 2) -> int:
    """Largest per-step batch that completes forward+backward (CUDA only).

    The probe runs forward/loss/backward + optimizer.step() on the model it is
    given; weights are snapshot before and restored after so the caller's model
    begins training from identical initial weights regardless of the probe.
    """
    if device == "cpu":
        return min(max_batch, 16)
    from ml.training.campaign_rng import capture_rng_state, restore_rng_state

    rng = capture_rng_state()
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
        restore_rng_state(rng)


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
    def __init__(self, exp_id: str, device: str, experiments_root: Path | None = None):
        self.exp_id = exp_id
        base = Path(experiments_root) if experiments_root else EXPERIMENTS_DIR
        self.dir = base / exp_id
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
        mp = Path((self.cfg or {}).get("manifest") or MANIFEST_CSV)
        sp = Path((self.cfg or {}).get("split_file") or SPLIT_JSON)
        mh = sha256_file(mp) if mp.exists() else "missing"
        sh = sha256_file(sp) if sp.exists() else "missing"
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
        if self.dir.exists() and any(self.dir.iterdir()) and not getattr(self, "_campaign_container", False):
            raise SystemExit("cannot create %s: dir not empty; use --resume or --new"
                             % self.dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_log()
        self.write_hashes()
        self.cfg["manifest_sha256"] = self.path("dataset_manifest_hash.txt").read_text().strip()
        self.cfg["split_sha256"] = self.path("split_hash.txt").read_text().strip()
        self.write_config()
        self.path("git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
        try:  # uncommitted code at launch is recorded verbatim (reproducibility)
            diff = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True,
                                  timeout=30).stdout
            if diff.strip():
                self.path("git_diff_at_create.patch").write_text(diff, encoding="utf-8")
            st = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, timeout=30).stdout
            if st.strip():  # untracked files are NOT in the patch -> commit before launch
                self.path("git_status_at_create.txt").write_text(st, encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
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
    # Set by train_experiment in selection=full_val mode; stored in every
    # checkpoint so --resume restores the lexicographic best key exactly.
    best_selection_key = None

    def _payload(self, epoch: int, model, opt, sched, scaler, history,
                 best_val_dice: float, best_epoch: int, *, include_rng: bool = False) -> dict:
        payload = {
            "best_selection_key": self.best_selection_key,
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
        if include_rng:
            from ml.training.campaign_rng import capture_rng_state
            payload["campaign_rng_v1"] = capture_rng_state()
            if getattr(self, "campaign_dataset", None) is not None:
                from ml.training.campaign_rng import capture_dataset_rng
                payload["dataset_rng_v1"] = capture_dataset_rng(self.campaign_dataset)
        rh = getattr(self, "_research_hooks", None)
        if rh is not None:
            payload["research_train_v1"] = rh.checkpoint_extra()
        if self.path("dataset_manifest_hash.txt").exists():
            payload["manifest_sha256"] = self.path("dataset_manifest_hash.txt").read_text().strip()
        if self.path("split_hash.txt").exists():
            payload["split_sha256"] = self.path("split_hash.txt").read_text().strip()
        payload["preprocessing_hash"] = (self.cfg or {}).get("preprocessing_hash")
        return payload

    def save_checkpoint(self, epoch: int, model, opt, sched, scaler, history,
                        best_val_dice: float, best_epoch: int, is_best: bool,
                        include_rng: bool = False):
        payload = self._payload(epoch, model, opt, sched, scaler, history,
                                best_val_dice, best_epoch, include_rng=include_rng)
        for name in ("checkpoint_last.pt",):
            tmp = self._ckpt(name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(self._ckpt(name))
            if is_best and name == "checkpoint_last.pt":
                best_tmp = self._ckpt("checkpoint_best.pt.tmp")
                torch.save(payload, best_tmp)
                best_tmp.replace(self._ckpt("checkpoint_best.pt"))

    def save_preeval(self, epoch: int, model, opt, sched, scaler, history,
                     best_val_dice: float, best_epoch: int, train_stats: dict = None,
                     include_rng: bool = False):
        """Snapshot taken after an epoch's training, before its validation.

        Written to checkpoints/checkpoint_preeval.pt (atomic tmp+replace). If
        the process dies during validation, ``--resume`` restores this state
        and re-runs ONLY that epoch's validation (``eval_pending_checkpoint``)
        instead of discarding the epoch. ``train_stats`` holds the epoch's
        measured train metrics so the history row is identical to an
        uninterrupted run. Never used for metrics itself.
        """
        payload = self._payload(
            epoch, model, opt, sched, scaler, history, best_val_dice, best_epoch,
            include_rng=include_rng,
        )
        if train_stats is not None:
            payload["train_stats"] = dict(train_stats)
        tmp = self._ckpt("checkpoint_preeval.pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(self._ckpt("checkpoint_preeval.pt"))

    def has_preeval(self) -> bool:
        return self._ckpt("checkpoint_preeval.pt").exists()

    def eval_pending_checkpoint(self, last_ck):
        """Pre-eval snapshot for the epoch right after ``last_ck``, else None.

        Only a snapshot whose epoch == last completed epoch + 1 and that carries
        ``train_stats`` qualifies; anything else is stale and ignored.
        """
        if not self.has_preeval():
            return None
        ck = self.load_checkpoint("checkpoint_preeval.pt")
        want = (int(last_ck["epoch"]) if last_ck is not None else 0) + 1
        if int(ck.get("epoch", -1)) != want or "train_stats" not in ck:
            return None
        return ck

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
        # Crash-time tracebacks stay on. The periodic all-thread dump is OPT-IN:
        # on 2026-11-04 (full_20261104_seed42 attempt 1) the 0xc0000005 AV in
        # python312.dll fired *inside* a dump_traceback_later dump while the main
        # thread was moving from npz read_array into backward (watchdog thread
        # walking a mutating frame stack). Slow 2048^2 npz loads trip the 15 s
        # timer constantly during full TRAIN epochs.
        faulthandler.enable()
        if os.environ.get("MARINEX_FAULTHANDLER_WATCHDOG", "").lower() in ("1", "true", "yes"):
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

    if getattr(args, "experiments_root", ""):
        set_experiments_dir(Path(args.experiments_root))
    seed_all(args.seed)
    dev = device_info(getattr(args, "device", "auto"))

    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    val_rows_all = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    val_rows = list(val_rows_all)
    if args.tiny:
        train_rows = _pick_tiny_scenes(train_rows, args.tiny_scenes)
        # Tiny gate must not evaluate the full 386-scene VAL every epoch:
        # use a small deterministic VAL subset for the smoke gate. The official
        # VAL split file is untouched; full 386-scene VAL remains for real runs.
        val_rows = _pick_tiny_scenes(sorted(val_rows, key=lambda x: x.sample_id),
                                     args.tiny_val_scenes)
    if args.train_images > 0:
        train_rows = _pick_oil_positives(train_rows, args.train_images)
    # Model-selection protocol. full_val (default for real runs): every VAL
    # scene, every epoch. The 48-scene cap survives only behind the explicit
    # legacy protocol (reproducing pre-2026-11-06 runs) or the tiny gate.
    selection = "legacy_val_dice" if args.tiny else (args.selection or "full_val")
    n_val_split = sum(1 for s in split_map.values() if s == "VAL")
    val_epoch_subset = int(getattr(args, "val_epoch_subset", 0) or 0)
    val_full_on_best = bool(getattr(args, "val_full_on_best", False))
    val_subset_path = None
    if val_epoch_subset > 0 and not args.tiny:
        val_subset_path = (Path(args.val_epoch_subset_file)
                           if getattr(args, "val_epoch_subset_file", "")
                           else None)
        if val_subset_path is None or not str(val_subset_path).strip():
            val_subset_path = EXPERIMENTS_DIR / args.experiment / "val_epoch_subset.json"
        if val_subset_path.exists():
            sub = json.loads(val_subset_path.read_text(encoding="utf-8"))
            ids = set(sub.get("sample_ids") or [])
            val_rows = sorted([r for r in val_rows_all if r.sample_id in ids],
                              key=lambda x: x.sample_id)
            if len(val_rows) != val_epoch_subset:
                raise SystemExit("val_epoch_subset file: expected %d scenes, got %d"
                                 % (val_epoch_subset, len(val_rows)))
        else:
            val_rows = _pick_val_subset(val_rows_all, val_epoch_subset)
    elif getattr(args, "val_max_scenes", 0) > 0 and not args.tiny:
        val_rows = _pick_val_subset(val_rows, int(args.val_max_scenes))
    if selection == "full_val" and getattr(args, "val_max_scenes", 0) > 0 and not val_epoch_subset:
        raise SystemExit("--val-max-scenes caps VAL; model selection must use all %d VAL scenes. "
                         "Use --selection legacy_val_dice only to reproduce the old protocol."
                         % n_val_split)
    if selection == "full_val" and not val_epoch_subset and len(val_rows) != n_val_split:
        raise SystemExit("full VAL: %d of %d VAL scenes available on disk; refusing a partial "
                         "selection set" % (len(val_rows), n_val_split))
    if val_epoch_subset and len(val_rows) != val_epoch_subset:
        raise SystemExit("val_epoch_subset=%d but %d VAL scenes resolved"
                         % (val_epoch_subset, len(val_rows)))

    # A2 hard-negative windows (TRAIN look-alikes only; validated hard).
    hn_origins, hn_cfg = {}, None
    if args.hard_negative_fraction > 0.0:
        if not args.hard_negative_index:
            raise SystemExit("--hard-negative-fraction > 0 needs --hard-negative-index")
        idx_path = Path(args.hard_negative_index)
        index = hard_negatives.load_index(idx_path)
        try:
            hn_origins = hard_negatives.validate_index(
                index, split_map, {r.sample_id: r.klass for r in rows}, sha256_file(SPLIT_JSON),
                {r.sample_id: (int(r.height), int(r.width)) for r in rows if r.height and r.width},
                tile=args.tile)
        except ValueError as exc:
            raise SystemExit("hard-negative index rejected: %s" % exc)
        train_ids = {r.sample_id for r in train_rows}
        hn_origins = {k: v for k, v in hn_origins.items() if k in train_ids}
        n_la = sum(1 for r in train_rows if r.klass == "lookalike")
        hn_cfg = {"index_path": str(idx_path), "index_sha256": hard_negatives.sha256_file(idx_path),
                  "detector": index["detector"], "fraction": float(args.hard_negative_fraction),
                  "classes": ["lookalike"], "train_lookalike_images": n_la,
                  "images_with_dark_windows": len(hn_origins),
                  "dark_windows_total": int(sum(len(v) for v in hn_origins.values()))}
    elif args.hard_negative_index:
        raise SystemExit("--hard-negative-index given but --hard-negative-fraction is 0")

    exp = Experiment(args.experiment, dev["device"])
    sampling_tables = None
    if args.hardneg_blobs or args.hardneg_weight != 1.0 or args.lookalike_weight != 1.0:
        from ml.data.real.retrain_sampling import load_tables
        if not args.hardneg_blobs or not args.sampling_tables:
            raise SystemExit("weighted sampling requires --hardneg-blobs and --sampling-tables")
        sampling_tables = load_tables(args.sampling_tables, args.hardneg_blobs, split_map,
                                      args.hardneg_weight, args.lookalike_weight)
    state = exp.state()
    if getattr(args, "campaign_v2", False) and state == "partial" and not args.resume:
        # A launch container may hold only this campaign's prelaunch evidence.
        allowed = {
            "expected_sampling.json",
            "supervisor.log",
            "supervisor_state.json",
            "supervisor.pid",
            "heartbeat.json",
            "logs",
            "failed_attempts",
        }
        import re
        unexpected = [p.name for p in exp.dir.iterdir()
                      if p.name not in allowed
                      and not re.fullmatch(r"attempt_[1-9][0-9]*\.(?:log|pid|spawn\.json)", p.name)]
        if unexpected:
            raise SystemExit("campaign container contains unexpected files; refusing overwrite")
        exp._campaign_container = True
        state = "empty"

    def fresh_cfg():
        pos_weight_requested = float(args.pos_weight)
        if pos_weight_requested < 0.0:
            pos_weight = _compute_pos_weight(train_rows)
            pos_weight_source = "auto_train_manifest_pixels"
        else:
            pos_weight = float(pos_weight_requested)
            pos_weight_source = "cli_explicit"
        if 0.0 < args.max_pos_weight < pos_weight:
            pos_weight = args.max_pos_weight
            pos_weight_source += "_capped_max_pos_weight"
        return {
            "experiment_id": args.experiment,
            "dataset": getattr(args, "_dataset_version", "REAL_S1_V1"),
            "stage": (
                "diagnostic_smoke"
                if getattr(args, "diagnostic_smoke", False)
                else ("tiny" if args.tiny else "train")
            ),
            "official_research_run": not (
                args.tiny
                or getattr(args, "diagnostic_smoke", False)
                or args.diagnostic_one_batch
                or args.diagnostic_train_then_eval
                or args.diagnostic_npz_scan
            ),
            "manifest": str(getattr(args, "_manifest_csv", MANIFEST_CSV)),
            "split_file": str(getattr(args, "_split_json", SPLIT_JSON)),
            "manifest_sha256": sha256_file(getattr(args, "_manifest_csv", MANIFEST_CSV))
            if getattr(args, "_manifest_csv", MANIFEST_CSV).exists()
            else "",
            "split_sha256": sha256_file(getattr(args, "_split_json", SPLIT_JSON))
            if getattr(args, "_split_json", SPLIT_JSON).exists()
            else "",
            "split_strategy": split_data.get("split_strategy"),
            "tile": args.tile, "channels": "VV_VH", "normalization": "clip(-50,10)",
            "loss": "BCE+Dice",
            "optimizer": getattr(args, "optimizer", "adamw") or "adamw",
            "optimizer_param_groups": getattr(args, "optimizer_param_groups", "legacy")
            or "legacy",
            "lr": args.lr,
            "weight_decay": float(getattr(args, "weight_decay", 1e-4) or 1e-4),
            "model": {"name": "unet", "in_channels": 2, "base_features": args.base_features},
            "epochs": args.epochs, "seed": args.seed,
            # LR schedule is sized to "epochs"; the run may end earlier (pilot runs).
            "stop_after_epoch": (int(args.stop_after_epoch) or None),
            "batch_size": args.batch_size, "grad_accumulation": args.accum,
            "amp": bool(args.amp and dev["device"] == "cuda"),
            "crops_per_image": args.crops, "augment_train": True,
            "positive_fraction": args.positive_fraction,
            "pos_weight": pos_weight,
            "pos_weight_requested": pos_weight_requested,
            "pos_weight_source": pos_weight_source,
            "brightness_db": args.brightness_db if args.brightness_db is not None else 0.0,
            "train_images": len(train_rows),
            "val_scenes": len(val_rows),
            "val_scenes_full_split": n_val_split,
            "val_sample_ids": [r.sample_id for r in val_rows]
            if (val_epoch_subset or getattr(args, "val_max_scenes", 0) > 0) and not args.tiny
            else "FULL_VAL",
            "val_epoch_subset": val_epoch_subset or None,
            "val_full_on_best": val_full_on_best,
            "sample_ids": [r.sample_id for r in train_rows],
            "scheduler": "constant" if args.constant_lr else "cosine", "device": dev,
            "dice_mode": args.dice_mode or "per_sample",
            "selection": selection,
            "val_protocol": real_s1_val.PROTOCOL_VERSION if selection == "full_val" else "legacy",
            "selection_rule": ("lexicographic (global P>=0.70 reachable, recall at P>=0.70, "
                               "AP_grid) on all VAL scenes" if selection == "full_val"
                               else "val_dice@0.5 on val_sample_ids"),
            "val_bootstrap": int(args.val_bootstrap),
            "workers": int(args.workers),
            "hard_negative": hn_cfg,
            **({"weighted_sampling": {"hardneg_blobs": args.hardneg_blobs,
                 "hardneg_weight": args.hardneg_weight, "lookalike_weight": args.lookalike_weight,
                 "sampling_tables": args.sampling_tables,
                 "table_sha256": sha256_file(Path(args.sampling_tables)),
                 "blob_counts": sampling_tables["blob_counts"]}} if sampling_tables else {}),
            "gpu_safety": (
                (
                    lambda: {
                        **load_policy(
                            pause_c=args.thermal_pause_c,
                            resume_c=args.thermal_resume_c,
                            emergency_stop_c=args.thermal_emergency_c,
                        ).as_dict(),
                        "thermal_guard": getattr(args, "_thermal_guard_resolved", None),
                    }
                )()
                if dev["device"] == "cuda"
                else None
            ),
            "pacing": {"train_cooldown_ms": args.train_cooldown_ms,
                       "eval_cooldown_ms": args.eval_cooldown_ms,
                       "eval_chunk_size": args.eval_chunk_size,
                       "eval_sync_every": args.eval_sync_every},
            "git_dirty_at_create": git_dirty(),
            **({"retrain_v2": {"scene_norm": args.scene_norm}} if getattr(args, "scene_norm", "") else {}),
        }
        if getattr(args, "research_config", ""):
            from ml.training.research.trainer_integration import (
                load_research_yaml,
                merge_research_yaml_into_cfg,
            )

            fresh = merge_research_yaml_into_cfg(fresh, load_research_yaml(Path(args.research_config)))
        return fresh

    if getattr(args, "require_resume", False) and args.resume:
        ck = exp.path("checkpoints/checkpoint_last.pt")
        if not ck.exists() and not exp.has_preeval():
            raise SystemExit(
                "--require-resume: no checkpoint at %s (refusing silent --resume no-op)" % ck)

    if state in ("absent", "empty"):
        if args.resume and getattr(args, "require_resume", False):
            raise SystemExit("experiment %r absent/empty but --require-resume set" % args.experiment)
        exp.cfg = fresh_cfg()
        exp.create()
        if val_epoch_subset > 0 and (val_subset_path is None or not val_subset_path.exists()):
            if val_subset_path is None:
                val_subset_path = exp.path("val_epoch_subset.json")
            val_subset_path.write_text(json.dumps({
                "n": val_epoch_subset,
                "sample_ids": [r.sample_id for r in val_rows],
                "method": "stratified_pick_val_subset",
                "seed": int(args.seed),
            }, indent=1), encoding="utf-8")
            exp.log("wrote fixed VAL epoch subset (%d scenes) -> %s"
                    % (val_epoch_subset, val_subset_path))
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
        if args.resume and exp.has_preeval():
            # epoch 1 trained but died during validation: resume at its eval
            exp.load_config()
            exp.verify_hashes()
            if args.epochs:
                exp.cfg["epochs"] = args.epochs
        elif args.new:
            exp.log("partial experiment dir; --new rewrites sidecars (no checkpoints).")
            exp.cfg = fresh_cfg()
            if exp.has_preeval():  # belongs to the abandoned start; never resume it
                exp._ckpt("checkpoint_preeval.pt").unlink()
        else:
            raise SystemExit("experiment %r exists but has no checkpoint (partial). "
                             "Pass --new to restart it, or inspect the dir first."
                             % args.experiment)
        resume_ck = None
    else:
        raise SystemExit("unexpected experiment state")

    # A resumed run must continue under exactly the protocol it started with.
    cfg_dice = exp.cfg.get("dice_mode", "per_sample")
    if args.brightness_db is not None and args.brightness_db != exp.cfg.get("brightness_db", 0.0):
        raise SystemExit("--brightness-db differs from the saved experiment config")
    cfg_sel = exp.cfg.get("selection", "legacy_val_dice")
    if args.dice_mode and args.dice_mode != cfg_dice:
        raise SystemExit("--dice-mode %s differs from the experiment's %s" % (args.dice_mode, cfg_dice))
    if args.selection and not args.tiny and args.selection != cfg_sel:
        raise SystemExit("--selection %s differs from the experiment's %s" % (args.selection, cfg_sel))
    selection = cfg_sel if not args.tiny else selection
    cfg_stop = exp.cfg.get("stop_after_epoch")
    if args.stop_after_epoch and int(args.stop_after_epoch) != (cfg_stop or 0):
        raise SystemExit("--stop-after-epoch %s differs from the experiment's %s"
                         % (args.stop_after_epoch, cfg_stop))
    cfg_hn = exp.cfg.get("hard_negative")
    if sampling_tables is not None:
        weighted_cfg = exp.cfg.get("weighted_sampling", {})
        if (weighted_cfg.get("table_sha256") != sha256_file(Path(args.sampling_tables))
                or weighted_cfg.get("hardneg_weight") != args.hardneg_weight
                or weighted_cfg.get("lookalike_weight") != args.lookalike_weight):
            raise SystemExit("weighted sampling config changed on resume")
    if (cfg_hn or None) != (hn_cfg or None):
        keys = ("index_sha256", "fraction")
        if not cfg_hn or not hn_cfg or any(cfg_hn.get(k) != hn_cfg.get(k) for k in keys):
            raise SystemExit("hard-negative settings differ from the experiment's config: "
                             "config=%s now=%s" % ({k: (cfg_hn or {}).get(k) for k in keys},
                                                   {k: (hn_cfg or {}).get(k) for k in keys}))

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

    if (
        getattr(args, "campaign_v2", False)
        and dev["device"] == "cuda"
        and resume_ck is None
        and not args.resume
    ):
        from ml.training.c0_thermal_qualification import require_supervisor_qualification

        _train_py = Path(__file__).resolve()
        require_supervisor_qualification(
            exp.path("logs", "c0_thermal_qualification.json"),
            expected_train_sha256=sha256_file(_train_py),
            expected_attempt=int(os.environ["MARINEX_C0_ATTEMPT"]),
            expected_supervisor=int(os.environ["MARINEX_C0_SUPERVISOR"]),
        )

    torch.manual_seed(args.seed)
    from ml.training.research.trainer_integration import (
        ResearchTrainHooks,
        build_model_for_experiment_config,
    )

    model = build_model_for_experiment_config(exp.cfg).to(dev["device"])
    research_hooks = None
    # measure_max_batch() runs forward/loss/backward + optimizer.step() on the
    # model it is given, which MUTATES weights. Snapshot now so the production
    # model starts training from identical initial weights after the probe.
    _pre_probe_weights = {k: v.detach().clone().to("cpu", copy=True)
                          for k, v in model.state_dict().items()}
    pos_weight = exp.cfg["pos_weight"]
    loss_fn = BCEWithDiceLoss(pos_weight=pos_weight,
                              dice_mode=exp.cfg.get("dice_mode", "per_sample")).to(dev["device"])
    research_hooks = None
    rtc_variant = str((exp.cfg.get("research") or {}).get("variant_id", "B0")).upper()
    if rtc_variant != "B0" or (exp.cfg.get("model") or {}).get("name") == "research_unet":
        mhash = exp.path("dataset_manifest_hash.txt").read_text().strip() if exp.path(
            "dataset_manifest_hash.txt").exists() else ""
        research_hooks = ResearchTrainHooks(
            exp.cfg, loss_fn, torch.device(dev["device"]), dataset_hash=mhash)
        exp._research_hooks = research_hooks
    from ml.training.research.optim_factory import build_optimizer

    opt_name = str(exp.cfg.get("optimizer", "AdamW"))
    pg_mode = str(exp.cfg.get("optimizer_param_groups", "legacy"))
    opt = build_optimizer(
        model,
        opt_name,
        lr=float(exp.cfg["lr"]),
        weight_decay=float(exp.cfg.get("weight_decay", 1e-4)),
        param_group_mode=pg_mode,
    )
    use_amp = bool(exp.cfg.get("amp", False))
    scaler = GradScaler("cuda", enabled=use_amp)
    epochs_total = int(exp.cfg["epochs"])
    sched = None if args.constant_lr \
        else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_total))
    last_epoch = last_epoch_to_run(epochs_total, exp.cfg.get("stop_after_epoch"))
    if last_epoch < epochs_total:
        exp.log("schedule sized to %d epochs; run ends after epoch %d (stop_after_epoch)"
                % (epochs_total, last_epoch))

    # --- batch sizing (fresh) vs preserved config (resume) ----------------------
    if state in ("absent", "empty") or (state == "partial" and args.new):
        if getattr(args, "campaign_v2", False):
            per_step = int(exp.cfg["batch_size"])
            accum = int(exp.cfg["grad_accumulation"])
            head = verify_approved_cuda_batch(
                model, exp.cfg["tile"], dev["device"], per_step, min_free_mb=500.0,
            )
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(_pre_probe_weights[k])
            del _pre_probe_weights
            exp.cfg["effective_batch_size"] = per_step * accum
            exp.cfg.setdefault("retrain_v2", {})["cuda_batch_headroom"] = head
            exp.write_config()
            exp.log("campaign_v2 batch verify: %s" % json.dumps(head, sort_keys=True))
        else:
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
    eval_pending = exp.eval_pending_checkpoint(resume_ck) if args.resume else None
    load_ck = eval_pending if eval_pending is not None else resume_ck
    if load_ck is not None:
        from ml.training.post_audit_train_resume import apply_campaign_resume

        rs = apply_campaign_resume(
            load_ck,
            model=model,
            opt=opt,
            sched=sched,
            scaler=scaler,
            exp=exp,
            selection=selection,
            campaign_rng_checkpoint=bool(getattr(args, "campaign_rng_checkpoint", False)),
            eval_pending=eval_pending is not None,
        )
        start_epoch = rs["start_epoch"]
        best_dice = rs["best_dice"]
        best_epoch = rs["best_epoch"]
        history = rs["history"]
        patience = rs["patience"]
        exp.log("RESUMED at epoch %d (best val dice=%.4f @epoch %d)%s"
                % (start_epoch, best_dice, best_epoch,
                   " -- training already done, re-running its VALIDATION from "
                   "checkpoint_preeval.pt" if eval_pending is not None else ""))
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

    # --- runtime diagnostics: telemetry, watchdog, CUDA stage sync -------------
    # Started AFTER the experiment dir is created/resumed (so the monitor's
    # log files never race the immutability guard) and BEFORE any diagnostic
    # branch, so npz-scan / one-batch / train-then-eval are also covered. The
    # monitor is a daemon; every sample/watchdog line is flushed immediately,
    # so a native crash of the training thread still leaves complete evidence
    # on disk. It can NEVER crash training.
    telemetry = TelemetryState(args.experiment)
    heartbeat = getattr(args, "_campaign_heartbeat", None)
    if heartbeat:
        heartbeat.telemetry = telemetry
        telemetry.campaign_heartbeat = heartbeat
    monitor = None
    if args.telemetry:
        monitor = GPUTelemetryMonitor(
            args.experiment, exp.log_dir,
            interval_s=max(0.5, float(args.telemetry_interval_s)),
            watchdog_timeout_s=float(args.watchdog_timeout_s),
            watchdog_repeat_s=float(args.watchdog_repeat_s))
        # Share the trainer's state object; otherwise samples always read the
        # monitor's private default (stage=idle, global_step=0).
        monitor.state = telemetry
        monitor.start()
        exp.log("telemetry monitor started -> %s"
                % (monitor.jsonl_path))
    if args.cuda_diagnostics:
        exp.log("CUDA diagnostics ENABLED: sync after forward/loss/backward/"
                "optimizer; pre-eval checkpoint snapshots; failure classification")
    cuda_diag = bool(args.cuda_diagnostics and dev["device"] == "cuda")

    if args.diagnostic_npz_scan:
        return _run_npz_scan_diagnostic(
            train_rows, val_rows, split_map, cache_dir=None, args=args)

    scene_norm_ref = None
    scene_norm_cache = None
    if getattr(args, "scene_norm", "") == "median":
        global _SCENE_NORM_REF, _SCENE_NORM_CACHE
        cache_arg = str(getattr(args, "scene_norm_cache", "") or "").strip()
        if cache_arg:
            from ml.data.real.scene_norm import load_median_cache
            scene_norm_cache = load_median_cache(cache_arg)
            _SCENE_NORM_CACHE = scene_norm_cache
            exp.log("scene-norm median cache loaded: %d scenes from %s"
                    % (len(scene_norm_cache), cache_arg))
        ref_path = exp.path("scene_norm_ref.json")
        if ref_path.exists():
            saved = json.loads(ref_path.read_text(encoding="utf-8"))
            scene_norm_ref = (float(saved["ref_ch0"]), float(saved["ref_ch1"]))
        else:
            from ml.data.real.scene_norm import train_reference_medians

            if (
                scene_norm_cache is not None
                and all(row.sample_id in scene_norm_cache for row in train_rows)
            ):
                # Strictly TRAIN rows only.
                scene_norm_ref = (
                    float(np.median([float(scene_norm_cache[r.sample_id]["scene_median_ch0"]) for r in train_rows])),
                    float(np.median([float(scene_norm_cache[r.sample_id]["scene_median_ch1"]) for r in train_rows])),
                )
            else:
                def _raw_train_images():
                    for row in train_rows:
                        img, _mask = _load_raw_pair(row)
                        if img is None:
                            raise SystemExit("scene-norm reference failed to load %s" % row.sample_id)
                        yield img

                # Reference is the median of TRAIN scene medians only.
                scene_norm_ref = train_reference_medians(_raw_train_images())
            ref_path.write_text(json.dumps({
                "scene_norm": "median",
                "ref_ch0": scene_norm_ref[0],
                "ref_ch1": scene_norm_ref[1],
                "n_train_scenes": len(train_rows),
                "valid_rule": "not (ch0 == 0 and ch1 == 0)",
                "source_split": "TRAIN",
                "cache_used": cache_arg or None,
            }, indent=1), encoding="utf-8")
        _SCENE_NORM_REF = scene_norm_ref
        exp.cfg["scene_norm"] = {
            "mode": "median",
            "ref_ch0": scene_norm_ref[0],
            "ref_ch1": scene_norm_ref[1],
            "ref_path": str(ref_path),
            "cache_path": cache_arg or None,
        }
        exp.write_config()
        exp.log("scene-norm median ref_ch0=%.6f ref_ch1=%.6f" % scene_norm_ref)

    ds = RealS1Dataset(train_rows, ["TRAIN"], split_map=split_map, augment=True,
                       crops_per_image=exp.cfg["crops_per_image"],
                       positive_fraction=float(exp.cfg["positive_fraction"]),
                       seed=args.seed,
                       hard_negative_fraction=float((exp.cfg.get("hard_negative") or {})
                                                    .get("fraction", 0.0)),
                       hard_negative_origins=hn_origins,
                       brightness_db=float(exp.cfg.get("brightness_db", 0.0)),
                       worker_seed_fix=bool(getattr(args, "worker_seed_fix", False)),
                       sampling_tables=sampling_tables,
                       scene_norm=getattr(args, "scene_norm", "") or "",
                       scene_norm_ref=scene_norm_ref,
                       scene_norm_cache=scene_norm_cache)
    if getattr(args, "worker_seed_fix", False):
        exp.cfg.setdefault("retrain_v2", {})["worker_seed_fix"] = True
        exp.write_config()

    if hn_origins:
        exp.log("A2 sampler: %d TRAIN look-alike images with %d dark windows; fraction=%.2f"
                % (len(hn_origins), sum(len(v) for v in hn_origins.values()),
                   ds.hard_negative_fraction))
    def _worker_init_crop_rng(worker_id: int) -> None:  # noqa: ARG001
        wi = torch.utils.data.get_worker_info()
        if wi is not None and hasattr(wi.dataset, "_refresh_worker_crop_rng"):
            wi.dataset._refresh_worker_crop_rng()

    from ml.data.real.dataset import SceneGroupedSampler
    from ml.data.real.retrain_sampling import SceneSampler
    if sampling_tables:
        sampler = SceneSampler(ds, sampling_tables, args.seed)
    elif getattr(args, "group_crops_by_scene", False):
        sampler = SceneGroupedSampler(ds, seed=args.seed)
        exp.log("opt-in group_crops_by_scene enabled (load each scene once per epoch)")
    else:
        sampler = None
    loader = torch.utils.data.DataLoader(
        ds, batch_size=per_step, shuffle=sampler is None, sampler=sampler, num_workers=args.workers,
        worker_init_fn=_worker_init_crop_rng if ds.worker_seed_fix and args.workers > 0 else None)

    if getattr(args, "campaign_rng_checkpoint", False):
        from ml.training.campaign_rng import restore_dataset_rng
        exp.campaign_dataset = ds
        if load_ck is not None:
            restore_dataset_rng(ds, load_ck.get("dataset_rng_v1"))

    if (
        getattr(args, "campaign_v2", False)
        and load_ck is None
        and not args.resume
        and not exp.has_last_checkpoint()
    ):
        exp.save_checkpoint(
            0,
            model,
            opt,
            sched,
            scaler,
            [],
            -1.0,
            0,
            is_best=False,
            include_rng=bool(getattr(args, "campaign_rng_checkpoint", False)),
        )
        exp.log(
            "campaign_v2: epoch-0 init checkpoint_last.pt before first training optimizer step "
            "(post batch-probe restore; campaign_rng=%s)"
            % bool(getattr(args, "campaign_rng_checkpoint", False))
        )

    if os.environ.get("MARINEX_CONSTRUCT_ONLY") == "1":
        exp.log("[CONSTRUCT_ONLY] dataset items=%d loader workers=%d; no training updates"
                % (len(ds.items), loader.num_workers))
        exp.close()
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

    # --- runtime diagnostics (telemetry started above) -------------------------
    eval_pacing = {"chunk_size": max(1, int(args.eval_chunk_size)),
                   "sync_every": int(args.eval_sync_every),
                   "cooldown_s": float(args.eval_cooldown_ms) / 1000.0}
    global_step = 0
    train_cooldown_s = max(0.0, float(args.train_cooldown_ms) / 1000.0)
    from ml.training.thermal_guard import merge_thermal_guard_config
    from dataclasses import asdict as _asdict

    args._thermal_guard_resolved = _asdict(
        merge_thermal_guard_config(
            getattr(args, "_thermal_guard_yaml", None),
            pause_c=args.thermal_pause_c,
            resume_c=args.thermal_resume_c,
            emergency_c=args.thermal_emergency_c,
        )
    )
    safety = make_safety_watcher(
        args,
        telemetry if args.telemetry else None,
        exp.log,
        dev["device"],
        log_dir=exp.log_dir,
        stop_path=exp.path("STOP"),
    )
    thermal = safety.check if safety is not None else None
    _thermal_ckpt_state = {"save": None}

    if safety is not None and hasattr(safety, "set_pause_checkpoint"):

        def _thermal_save_checkpoint():
            save_fn = _thermal_ckpt_state.get("save")
            if save_fn is not None:
                save_fn()

        safety.set_pause_checkpoint(_thermal_save_checkpoint)
        safety.set_abort_checkpoint(_thermal_save_checkpoint)
    if safety is not None:
        import atexit
        atexit.register(safety.close)
    exp.log("pacing: train_cooldown_ms=%d eval_cooldown_ms=%d thermal_pause_c=%s "
            "thermal_resume_c=%s (execution pacing only; math unchanged)"
            % (args.train_cooldown_ms, args.eval_cooldown_ms,
               safety.policy.pause_c if safety else "off",
               safety.policy.resume_c if safety else "off"))

    def pace() -> None:
        if exp.path("STOP").exists():
            raise SystemExit(85)
        sleep_s = train_cooldown_s
        if safety is not None and safety.policy.step_extra_cooldown_ms_per_c > 0:
            t = safety.temp
            soft = safety.policy.step_extra_cooldown_soft_c
            if t is not None and t > soft:
                sleep_s += (t - soft) * safety.policy.step_extra_cooldown_ms_per_c / 1000.0
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        if thermal is not None:
            thermal()

    def stage_sync(stage: str, epoch_=None, gstep_=None, batch_=None):
        """Sync + log-and-reraise at a named stage under --cuda-diagnostics."""
        if not cuda_diag:
            return
        if telemetry is not None:
            telemetry.set_stage(stage, epoch=epoch_, global_step=gstep_, batch=batch_)
        try:
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            handle_cuda_sync_failure(exp, telemetry, stage, epoch=epoch_,
                                     global_step=gstep_, batch=batch_, exc=exc)

    t0 = time.time()
    for epoch in range(start_epoch, last_epoch + 1):
        ds.set_epoch(epoch)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        if heartbeat:
            heartbeat.update(phase="train", epoch=epoch, scenes_done=0)
        # resumed mid-epoch: training already ran, only validation is pending
        skip_train = eval_pending is not None and epoch == int(eval_pending["epoch"])
        model.train()
        tot, n = 0.0, 0
        tp, fp, fn = 0, 0, 0
        pos_px, tot_px = 0, 0
        comp_sum = torch.zeros(3, dtype=torch.float64)  # bce, dice_positive, dice_empty
        draws = Counter()       # (class, draw) -> crops
        draws_empty = Counter()  # (class, draw) -> crops with an empty mask
        draws_pos = Counter()    # (class, draw) -> positive pixels
        blob_crops = 0
        t_ep = time.time()
        opt.zero_grad(set_to_none=True)
        micro = 0

        def step_opt():
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        _thermal_ckpt_state["save"] = lambda: exp.save_checkpoint(
            epoch,
            model,
            opt,
            sched,
            scaler,
            history,
            best_dice,
            best_epoch,
            is_best=False,
            include_rng=getattr(args, "campaign_rng_checkpoint", False),
        )
        if safety is not None and hasattr(safety, "set_training_context"):
            safety.set_training_context(epoch=epoch, global_step=global_step)

        for img, mask, _meta in (() if skip_train else loader):
            if exp.path("STOP").exists():
                raise SystemExit(85)
            if thermal is not None:
                thermal()
            if safety is not None and hasattr(safety, "set_training_context"):
                safety.set_training_context(epoch=epoch, global_step=global_step)
            if telemetry is not None:
                telemetry.set_stage("data_load", epoch=epoch, global_step=global_step,
                                    batch=micro)
            img = img.to(dev["device"])
            mask = mask.to(dev["device"])
            if telemetry is not None:
                telemetry.set_stage("host_to_device", epoch=epoch,
                                    global_step=global_step, batch=micro)
            try:
                with autocast("cuda", enabled=use_amp):
                    if telemetry is not None:
                        telemetry.set_stage("forward", epoch=epoch,
                                            global_step=global_step, batch=micro)
                    if research_hooks is not None and research_hooks.uses_multitask:
                        loss, logits = research_hooks.training_forward_loss(
                            model, img, mask, _meta, accum)
                    else:
                        if isinstance(model, ModularResearchUNet):
                            logits = model(img, return_contract=False)
                        else:
                            logits = model(img)
                        if telemetry is not None:
                            telemetry.set_stage("loss", epoch=epoch,
                                                global_step=global_step, batch=micro)
                        loss = loss_fn(logits, mask) / accum
                if telemetry is not None:
                    telemetry.set_stage("backward", epoch=epoch,
                                        global_step=global_step, batch=micro)
                scaler.scale(loss).backward()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:  # noqa: BLE001
                from ml.training.post_audit_train_resume import training_microbatch_oom

                if training_microbatch_oom(exc, strict_oom=bool(getattr(args, "strict_oom", False))) == "strict_exit":
                    payload = exp._payload(
                        epoch, model, opt, sched, scaler, history, best_dice, best_epoch,
                        include_rng=getattr(args, "campaign_rng_checkpoint", False),
                    )
                    payload["diagnostic"] = "strict_oom_mid_epoch_not_resumable"
                    diag = exp._ckpt("checkpoint_strict_oom_diagnostic.pt.tmp")
                    torch.save(payload, diag)
                    diag.replace(exp._ckpt("checkpoint_strict_oom_diagnostic.pt"))
                    exp.log("strict OOM: wrote checkpoint_strict_oom_diagnostic.pt (checkpoint_last unchanged)")
                    raise SystemExit(
                        "strict OOM at epoch %d micro=%d: %s" % (epoch, micro, exc))
                torch.cuda.empty_cache()
                opt.zero_grad(set_to_none=True)
                exp.log("  [OOM-guard] skipped microbatch (empty_cache); "
                        "per_step=%d accum=%d" % (per_step, accum))
                micro = 0
                continue
            micro += 1
            tot += float(loss.item()) * accum * img.size(0)
            n += img.size(0)
            if loss_fn.last is not None:
                comp_sum += loss_fn.last.double().cpu() * img.size(0)
            msum = mask.flatten(1).sum(1).tolist()
            if sampling_tables is not None:
                blob_crops += int(_meta["zero_overlap_blob_crop"].sum())
            for kl, dr, ms in zip(_meta.get("klass", []), _meta.get("draw", []), msum):
                draws[(kl, dr)] += 1
                draws_pos[(kl, dr)] += int(ms)
                if ms == 0:
                    draws_empty[(kl, dr)] += 1
            prob = torch.sigmoid(logits.detach().float())
            pred = (prob >= 0.5).float()
            tp += int((pred * mask).sum().item())
            fp += int((pred * (1 - mask)).sum().item())
            fn += int(((1 - pred) * mask).sum().item())
            pos_px += int(mask.sum().item())
            tot_px += int(mask.numel())
            if micro % accum == 0:
                step_opt()
                global_step += 1
                if research_hooks is not None:
                    research_hooks.after_optimizer_step(model, global_step)
                micro = 0
                if telemetry is not None:
                    telemetry.set_stage("optimizer_step", epoch=epoch,
                                        global_step=global_step, batch=None,
                                        bump_progress=True)
                    if dev["device"] != "cpu":
                        try:
                            telemetry.update_cuda_mem(
                                round(torch.cuda.memory_allocated() / 1048576.0, 1),
                                round(torch.cuda.memory_reserved() / 1048576.0, 1))
                        except Exception:  # noqa: BLE001
                            pass
                    telemetry.set_stage("idle", epoch=epoch, global_step=global_step)
                stage_sync("optimizer_step", epoch, global_step)
                pace()
        if micro > 0:
            step_opt()
            global_step += 1
            stage_sync("optimizer_step", epoch, global_step)
            if telemetry is not None:
                telemetry.set_stage("idle", epoch=epoch, global_step=global_step)
        if sched is not None and not skip_train:  # restored state is post-step
            sched.step()

        tl = tot / max(n, 1)
        tiou = tp / max(tp + fp + fn, 1.0)
        tdice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        ep_s = round(time.time() - t_ep, 2)
        comp = (comp_sum / max(n, 1)).tolist()
        sampling = {
            "epoch": epoch, "crops": int(n), "positive_pixel_fraction": (pos_px / tot_px) if tot_px else 0.0,
            "by_class_draw": {"%s/%s" % k: {"crops": v, "empty_crops": draws_empty[k],
                                             "positive_pixels": draws_pos[k]}
                              for k, v in sorted(draws.items())},
            "note": ("counts come from per-crop metadata, valid for any --workers"),
            **({"zero_overlap_blob_crops": blob_crops,
                "zero_overlap_blob_crop_share": blob_crops / max(n, 1)} if sampling_tables else {}),
        }

        model.eval()
        if heartbeat:
            heartbeat.update(phase="checkpoint")
        if skip_train:
            ts = eval_pending["train_stats"]
            tl, tiou, tdice = ts["train_loss"], ts["train_iou"], ts["train_dice"]
            ep_s, pos_px, tot_px = ts["epoch_seconds"], ts["pos_px"], ts["tot_px"]
            global_step = int(ts.get("global_step", global_step))
            comp = ts.get("loss_components", [None, None, None])
            sampling = ts.get("sampling", sampling)
            eval_pending = None
        else:
            exp.path("logs").mkdir(parents=True, exist_ok=True)
            exp.path("logs", "sampling_epoch_%02d.json" % epoch).write_text(
                json.dumps(sampling, indent=1), encoding="utf-8")
            if epoch == 1 and getattr(ds, "scene_norm_audit", None):
                exp.path("logs", "scene_norm_epoch_01.json").write_text(
                    json.dumps(ds.scene_norm_audit, indent=1), encoding="utf-8")
            exp.save_preeval(
                epoch, model, opt, sched, scaler, history, best_dice, best_epoch,
                include_rng=bool(getattr(args, "campaign_rng_checkpoint", False)),
                train_stats={"train_loss": tl, "train_iou": tiou,
                                          "train_dice": tdice, "epoch_seconds": ep_s,
                                          "pos_px": pos_px, "tot_px": tot_px,
                                          "global_step": global_step,
                                          "loss_components": comp, "sampling": sampling})
        bcd = sampling["by_class_draw"]
        n_crops = max(1, sampling["crops"])
        lr_now = float(opt.param_groups[0]["lr"])
        row = {
            "epoch": epoch, "train_loss": round(tl, 6), "train_iou": round(tiou, 6),
            "train_dice": round(tdice, 6),
            "lr": lr_now, "positive_fraction": (pos_px / tot_px) if tot_px else 0.0,
            "epoch_seconds": ep_s,
            "train_bce": None if comp[0] is None else round(comp[0], 6),
            "train_dice_positive": None if comp[1] is None else round(comp[1], 6),
            "train_dice_empty": None if comp[2] is None else round(comp[2], 6),
            "empty_crop_fraction": round(sum(v["empty_crops"] for v in bcd.values()) / n_crops, 6),
            "crops_hard_negative": sum(v["crops"] for k, v in bcd.items() if k.endswith("/hard_negative")),
            "crops_lookalike": sum(v["crops"] for k, v in bcd.items() if k.startswith("lookalike/")),
        }

        if selection == "full_val":
            if heartbeat:
                heartbeat.update(phase="val_subset" if val_epoch_subset else "val_full", scenes_done=0)
            val_dir = exp.path("val")
            val_dir.mkdir(parents=True, exist_ok=True)
            partial = val_dir / ("epoch_%02d.partial.jsonl" % epoch)
            if not skip_train and partial.exists():
                partial.unlink()  # weights changed since that partial pass
            th0 = safety.stats() if safety is not None else {}
            table, val_loss, val_s = full_val_evaluate(
                model, val_rows, split_map, tile=exp.cfg["tile"], device=dev["device"],
                eval_pacing=eval_pacing, telemetry=telemetry, throttle=thermal,
                dice_mode=exp.cfg.get("dice_mode", "per_sample"), partial_path=partial,
                log=exp.log, expected_scenes=len(val_rows))
            real_s1_val.save_table(table, val_dir / ("epoch_%02d_scenes.npz" % epoch))
            summ = real_s1_val.summarize(table, n_boot=int(exp.cfg.get("val_bootstrap", 1000)),
                                         seed=int(args.seed))
            summ.update({"epoch": epoch, "checkpoint_weights": "end of epoch %d" % epoch,
                         "val_seconds": round(val_s, 1)})
            (val_dir / ("epoch_%02d_summary.json" % epoch)).write_text(
                json.dumps(summ, indent=1), encoding="utf-8")
            partial.unlink(missing_ok=True)
            at05 = summ["at_threshold_0.5"]["global"]
            rep_t = summ["at_report_threshold"]
            op = summ["operating_point_global"]
            th1 = safety.stats() if safety is not None else {}
            row.update({
                "val_loss": round(val_loss, 6),
                "val_iou": at05["iou"], "val_dice": at05["dice"],
                "val_precision": at05["precision"], "val_recall": at05["recall"],
                "val_fpr": at05["false_positive_rate"], "val_fnr": round(1 - at05["recall"], 6),
                "val_pr_auc": summ["ap_grid_global"], "val_roc_auc": None,
                "val_scenes": summ["n_scenes"], "val_ap_grid": summ["ap_grid_global"],
                "val_r_at_p70": op.get("recall") if op.get("reachable") else None,
                "val_p70_threshold": op.get("threshold") if op.get("reachable") else None,
                "val_max_precision": summ["max_global_precision"],
                "val_report_threshold": summ["report_threshold"],
                "val_oil_precision": rep_t["oil_scenes"]["precision"],
                "val_oil_recall": rep_t["oil_scenes"]["recall"],
                "val_no_oil_fpr": rep_t["no_oil_pixel_fpr"],
                "val_lookalike_fpr": rep_t["lookalike_pixel_fpr"],
                "val_object_f1": rep_t["objects"]["object_f1"],
                "selection_key": json.dumps(summ["selection_key"]),
                "val_seconds": round(val_s, 1),
                "thermal_pauses": th1.get("pauses", 0) - th0.get("pauses", 0),
                "thermal_paused_s": round(th1.get("paused_s", 0) - th0.get("paused_s", 0), 1),
            })
            key = summ["selection_key"]
            improved = exp.best_selection_key is None or key > list(exp.best_selection_key)
            if improved:
                exp.best_selection_key = key
            val_line = real_s1_val.headline(summ)
            cur_dice = float(at05["dice"])
        else:
            val_res = evaluate_split(model, val_rows, split_map, ["VAL"],
                                     tile=exp.cfg["tile"], device=dev["device"],
                                     chunk_size=eval_pacing["chunk_size"],
                                     sync_every=eval_pacing["sync_every"],
                                     cooldown_s=eval_pacing["cooldown_s"],
                                     telemetry=telemetry, throttle=thermal)
            val_met = aggregate_metrics(val_res, 0.5)
            val_loss = _raster_loss(model, val_rows, split_map, dev["device"],
                                    exp.cfg["tile"],
                                    cooldown_s=eval_pacing["cooldown_s"],
                                    telemetry=telemetry, throttle=thermal)
            row.update({
                "val_loss": round(val_loss, 6),
                "val_iou": round(float(val_met["iou"]), 6),
                "val_dice": round(float(val_met["dice"]), 6),
                "val_precision": round(float(val_met["precision"]), 6),
                "val_recall": round(float(val_met["recall"]), 6),
                "val_fpr": round(float(val_met["false_positive_rate"]), 6),
                "val_fnr": round(float(val_met["false_negative_rate"]), 6),
                "val_pr_auc": round(float(val_met["pr_auc"]), 6),
                "val_roc_auc": round(float(val_met["roc_auc"]), 6),
                "val_scenes": len(val_res),
            })
            cur_dice = float(val_met["dice"])
            improved = cur_dice > best_dice
            val_line = "val_dice=%.4f val_iou=%.4f" % (val_met["dice"], val_met["iou"])
        tsnap = telemetry.snapshot() if telemetry is not None else {}
        row["gpu_temp_c"] = tsnap.get("gpu_temp")
        row["gpu_power_w"] = tsnap.get("gpu_power_w")
        history.append(row)
        exp.append_history(row)
        if telemetry is not None:
            exp.log("  [RGB] %s" % temp_summary_line(telemetry))

        if improved:
            best_dice = cur_dice
            best_epoch = epoch
            patience = 0
        else:
            patience += 1

        if telemetry is not None:
            telemetry.set_stage("checkpoint", epoch=epoch, global_step=global_step)
        exp.save_checkpoint(epoch, model, opt, sched, scaler, history,
                            best_dice, best_epoch, is_best=improved,
                            include_rng=getattr(args, "campaign_rng_checkpoint", False))
        if telemetry is not None:
            telemetry.mark_checkpoint(str(exp.ckpt_dir / "checkpoint_last.pt"))
        stage_sync("checkpoint", epoch, global_step)
        exp.write_metrics({
            "experiment_id": args.experiment, "config": exp.cfg,
            "hardware": dev, "git_commit": git_commit(), "git_dirty": git_dirty(),
            "dataset": rep,
            "best": {"epoch": best_epoch, "val_dice_at_0.5": best_dice,
                     "selection": selection, "selection_key": exp.best_selection_key},
            "epochs": history, "training_seconds": round(time.time() - t0, 1),
        })
        exp.log("  epoch %02d/%02d train_loss=%.4f (bce=%s dice_pos=%s dice_empty=%s) "
                "train_dice=%.4f | %s [%.0fs] lr=%.2e%s"
                % (epoch, epochs_total, tl, row["train_bce"], row["train_dice_positive"],
                   row["train_dice_empty"], tdice, val_line, ep_s, lr_now,
                   "  * best" if improved else ""))

        reload_flag = exp.path("INTENTIONAL_RELOAD")
        if reload_flag.exists():
            exp.log("  intentional reload after epoch %d (exit 88)" % epoch)
            raise SystemExit(88)
        min_epochs = int(getattr(args, "min_epochs_before_stop", 0) or 0)
        if (args.patience and not args.tiny and epoch >= min_epochs
                and patience >= args.patience):
            exp.log("  early stopping at epoch %d (patience %d, min_epochs %d)"
                    % (epoch, args.patience, min_epochs))
            break

    if selection == "full_val":
        return _finish_full_val(exp, args, dev, rep, history, t0, telemetry, monitor, safety,
                                model=model,
                                val_rows_all=val_rows_all if val_full_on_best else None,
                                split_map=split_map, eval_pacing=eval_pacing)

    # --- best model: VAL threshold scan + predictions ---------------------------
    best_ck = exp.load_checkpoint("checkpoint_best.pt")
    model.load_state_dict(best_ck["model_state_dict"])
    model.eval()
    best_epoch = int(best_ck["best_epoch"])
    best_dice = float(best_ck["best_val_dice"])
    val_res = evaluate_split(model, val_rows, split_map, ["VAL"],
                             tile=exp.cfg["tile"], device=dev["device"],
                             chunk_size=eval_pacing["chunk_size"],
                             sync_every=eval_pacing["sync_every"],
                             cooldown_s=eval_pacing["cooldown_s"],
                             telemetry=telemetry, throttle=thermal)
    scan = threshold_scan(val_res, [round(0.25 + 0.05 * i, 2) for i in range(11)])
    best_scan = max(scan, key=lambda m: m["dice"])
    torch.save({r["sample_id"]: {"probs": r["probs"], "targets": r["targets"],
                                 "klass": r["klass"]} for r in val_res},
               exp.path("val_predictions.pt"))
    _fig_training_curve(exp.dir, history)

    if telemetry is not None:
        exp.log("[RGB/END] " + temp_summary_line(telemetry)
                + " | watchdog_events=%d" % telemetry.watchdog_events)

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
    if monitor is not None:
        monitor.stop()
    exp.close()
    return exp.dir


def _finish_full_val(exp, args, dev, rep, history, t0, telemetry, monitor, safety, *,
                     model=None, val_rows_all=None, split_map=None, eval_pacing=None) -> Path:
    """Final metrics for selection=full_val. The best epoch's full-VAL pass
    already ran on exactly the weights stored in checkpoint_best.pt, so no
    re-evaluation (and no multi-GB val_predictions.pt) is needed unless
  ``--val-full-on-best`` requests a one-shot full split. TEST is NOT touched."""
    best_ck = exp.load_checkpoint("checkpoint_best.pt")
    best_epoch = int(best_ck["best_epoch"])
    summ = json.loads(exp.path("val", "epoch_%02d_summary.json" % best_epoch)
                      .read_text(encoding="utf-8"))
    if (val_rows_all and split_map and eval_pacing and model is not None
            and getattr(args, "val_full_on_best", False)):
        if getattr(args, "_campaign_heartbeat", None):
            args._campaign_heartbeat.update(phase="val_full", scenes_done=0)
        model.load_state_dict(best_ck["model_state_dict"])
        model.eval()
        thermal = safety.check if safety is not None else None
        table, _, val_s = full_val_evaluate(
            model, val_rows_all, split_map, tile=exp.cfg["tile"], device=dev["device"],
            eval_pacing=eval_pacing, telemetry=telemetry, throttle=thermal,
            dice_mode=exp.cfg.get("dice_mode", "per_sample"), partial_path=None,
            log=exp.log, expected_scenes=len(val_rows_all))
        real_s1_val.save_table(table, exp.path("val", "best_full_val_scenes.npz"))
        summ_full = real_s1_val.summarize(table, n_boot=int(exp.cfg.get("val_bootstrap", 1000)),
                                          seed=int(args.seed))
        summ_full.update({"epoch": best_epoch, "checkpoint_weights": "checkpoint_best",
                          "val_seconds": round(val_s, 1), "protocol": "full_val_once_on_best"})
        exp.path("val", "best_full_val_summary.json").write_text(
            json.dumps(summ_full, indent=1), encoding="utf-8")
        exp.log("val-full-on-best: %d scenes in %.0fs | %s"
                % (summ_full["n_scenes"], val_s, real_s1_val.headline(summ_full)))
        summ = summ_full
    _fig_training_curve(exp.dir, history)
    if telemetry is not None:
        exp.log("[RGB/END] " + temp_summary_line(telemetry)
                + " | watchdog_events=%d" % telemetry.watchdog_events)
    final = {
        "experiment_id": args.experiment,
        "best": {"epoch": best_epoch, "selection": "full_val",
                 "selection_rule": exp.cfg.get("selection_rule"),
                 "selection_key": summ["selection_key"],
                 "operating_point_global": summ["operating_point_global"],
                 "operating_point_oil_scenes": summ["operating_point_oil_scenes"],
                 "report_threshold": summ["report_threshold"], "report_rule": summ["report_rule"],
                 "at_report_threshold": summ["at_report_threshold"],
                 "ap_grid_global": summ["ap_grid_global"], "bootstrap": summ["bootstrap"],
                 "val_summary_file": str(exp.path("val", "epoch_%02d_summary.json" % best_epoch))},
        "val_protocol": real_s1_val.PROTOCOL_VERSION,
        "train_positive_pixels": rep["train_positive_pixels"],
        "training_seconds": round(time.time() - t0, 1),
        "thermal": safety.stats() if safety is not None else None,
        "checkpoint": str(exp.ckpt_dir / "checkpoint_best.pt"),
        "test_evaluated": False,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    exp.write_metrics({"experiment_id": args.experiment, "config": exp.cfg,
                       "hardware": dev, "git_commit": git_commit(), "git_dirty": git_dirty(),
                       "dataset": rep, "epochs": history, **final})
    exp.log("DONE in %.1fs | best epoch %d (full VAL, %d scenes) | %s"
            % (final["training_seconds"], best_epoch, summ["n_scenes"], real_s1_val.headline(summ)))
    if monitor is not None:
        monitor.stop()
    if safety is not None:
        safety.close()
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="resumable REAL_S1_V1 U-Net training")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="force compute device (cpu avoids dGPU for stability)")
    ap.add_argument("--experiment", required=True, help="id (dir under experiments root)")
    ap.add_argument("--experiments-root", default="",
                    help="opt-in run root (e.g. experiments/runs); default experiments/real_s1")
    ap.add_argument("--tiny", action="store_true",
                    help="tiny overfit gate: 16 scenes / 25 epochs / 256 crops")
    ap.add_argument("--diagnostic-smoke", action="store_true",
                    help="NON-RESEARCH smoke: skips full TRAIN/VAL inventory preflight; "
                         "requires --experiments-root containing 'diagnostic'; "
                         "never use for official model-selection runs")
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
    ap.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        help="adamw|sgd|sgd_nesterov|lion|radam (B0: adamw legacy only)",
    )
    ap.add_argument(
        "--optimizer-param-groups",
        type=str,
        default="legacy",
        choices=("legacy", "no_decay_on_norm"),
        help="legacy = historical single-group AdamW; research grouping otherwise",
    )
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16, help="requested effective batch")
    ap.add_argument("--accum", type=int, default=0,
                    help="gradient accumulation steps (0 = auto from measured batch)")
    ap.add_argument("--base-features", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=6, help="0 = disabled (tiny always full)")
    ap.add_argument("--min-epochs-before-stop", type=int, default=0,
                    help="early stop only after this epoch number (0 = off)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--crops", type=int, default=16, help="crops per image per epoch")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--positive-fraction", type=float, default=0.5)
    ap.add_argument("--brightness-db", type=float, default=None,
                    help="TRAIN-only shared-channel uniform dB shift, amplitude 0..3; default off")
    ap.add_argument("--pos-weight", type=float, default=-1.0,
                    help="-1=auto from TRAIN, 0=unweighted, >0 explicit")
    ap.add_argument("--max-pos-weight", type=float, default=0.0,
                    help="cap auto/explicit pos_weight (>0); 0 = uncapped")
    ap.add_argument("--stop-after-epoch", type=int, default=0,
                    help="end the run after this epoch; the cosine LR schedule stays sized "
                         "to --epochs, so epoch k gets the same LR as in a full run (0 = all)")
    ap.add_argument("--constant-lr", action="store_true",
                    help="no LR schedule (constant lr); default cosine")
    ap.add_argument("--train-images", type=int, default=0,
                    help="0=all TRAIN; >0 first-N oil-positive TRAIN images (control)")
    ap.add_argument("--val-max-scenes", type=int, default=0,
                    help="cap VAL scenes per epoch (0=full; ignored with --tiny)")
    ap.add_argument("--tiny-scenes", type=int, default=16)
    ap.add_argument("--tiny-val-scenes", type=int, default=8,
                    help="tiny gate uses a VAL subset of this many scenes "
                         "(official VAL split file is not modified)")
    ap.add_argument("--amp", action="store_true", default=True,
                    help="AMP autocast+GradScaler on CUDA (CPU no-op)")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--telemetry", action="store_true", default=True,
                    help="background GPU-health sampler -> logs/gpu_health.jsonl "
                         "(nvidia-smi; never crashes training)")
    ap.add_argument("--no-telemetry", dest="telemetry", action="store_false")
    ap.add_argument("--telemetry-interval-s", type=float, default=5.0,
                    help="telemetry poll interval in seconds")
    ap.add_argument("--watchdog-timeout-s", type=float, default=0.0,
                    help=">0: emit a DIAGNOSE-ONLY watchdog event (never kills) "
                         "after this many seconds without a completed batch/epoch")
    ap.add_argument("--watchdog-repeat-s", type=float, default=60.0,
                    help="min seconds between watchdog diagnostic events")
    ap.add_argument("--cuda-diagnostics", action="store_true",
                    help="sync the CUDA stream after forward/loss/backward/"
                         "optimizer_step/checkpoint stages (surfaces async errors "
                         "at the exact stage; re-raises, never swallows), write a "
                         "checkpoints/checkpoint_preeval.pt safety snapshot before "
                         "each epoch's validation, and write failure-classification "
                         "evidence to logs/ on crash")
    ap.add_argument("--cuda-launch-blocking", action="store_true",
                    help="set CUDA_LAUNCH_BLOCKING=1 BEFORE CUDA initialization "
                         "(synchronous kernel launches; slower, diagnostic only)")
    ap.add_argument("--eval-chunk-size", type=int, default=8,
                    help="validation tiles per evaluate_split chunk (predictions "
                         "identical for any value; pacing only)")
    ap.add_argument("--eval-sync-every", type=int, default=4,
                    help="CUDA-synchronize every N validation chunks (0=off; "
                         "pacing only, predictions unchanged)")
    ap.add_argument("--eval-cooldown-ms", type=int, default=0,
                    help="sleep ms after each validation chunk (pacing only; "
                         "predictions unchanged)")
    ap.add_argument("--train-cooldown-ms", type=int, default=0,
                    help="sleep ms after each optimizer step (pacing only; "
                         "lowers GPU duty cycle, math unchanged)")
    # GPU safety is mandatory on CUDA and comes from configs/gpu_safety.yaml;
    # these flags may only make it STRICTER (looser / <=0 values are refused).
    ap.add_argument("--thermal-pause-c", type=float, default=None,
                    help="stricter pause threshold than configs/gpu_safety.yaml")
    ap.add_argument("--thermal-resume-c", type=float, default=None,
                    help="stricter resume threshold than configs/gpu_safety.yaml")
    ap.add_argument("--thermal-emergency-c", type=float, default=None,
                    help="stricter emergency-stop threshold than configs/gpu_safety.yaml")
    ap.add_argument("--selection", choices=["full_val", "legacy_val_dice"], default=None,
                    help="model-selection protocol (default full_val: all VAL scenes, "
                         "lexicographic P>=0.70-reachable / recall@P>=0.70 / AP_grid)")
    ap.add_argument("--dice-mode", choices=list(DICE_MODES), default=None,
                    help="per_sample (baseline, default) or positive_only (A1)")
    ap.add_argument("--val-bootstrap", type=int, default=1000,
                    help="scene-bootstrap replicates for full-VAL 95%% intervals")
    ap.add_argument("--hard-negative-index", default="",
                    help="A2: dark-window index JSON from build_real_s1_hard_negative_index.py")
    ap.add_argument("--hard-negative-fraction", type=float, default=0.0,
                    help="A2: probability a TRAIN look-alike crop is drawn from a dark window")
    ap.add_argument("--worker-seed-fix", action="store_true",
                    help="v2: per-DataLoader-worker RNG for crop sampling (default off)")
    ap.add_argument("--require-resume", action="store_true",
                    help="v2: exit if --resume but no checkpoint_last.pt exists")
    ap.add_argument("--val-epoch-subset", type=int, default=0,
                    help="v2 option C: fixed stratified VAL subset per epoch (0=off)")
    ap.add_argument("--val-epoch-subset-file", default="",
                    help="path to saved VAL subset list (default: <exp>/val_epoch_subset.json)")
    ap.add_argument("--val-full-on-best", action="store_true",
                    help="v2 option C: one full-split VAL pass on checkpoint_best at end")
    ap.add_argument("--scene-norm", choices=["", "median"], default="",
                    help="opt-in per-scene median norm; empty keeps the historical clip-only path")
    ap.add_argument("--scene-norm-cache", default="",
                    help="opt-in JSON cache of per-scene (med0, med1, invalid_fraction)")
    ap.add_argument("--group-crops-by-scene", action="store_true",
                    help="opt-in: group all crops of each scene consecutively so NPZ loads once/epoch")
    ap.add_argument("--campaign-v2", action="store_true", help="opt-in lock, STOP/DONE and heartbeat")
    ap.add_argument("--campaign-rng-checkpoint", action="store_true",
                    help="campaign: save/restore Python/NumPy/Torch RNG in checkpoints")
    ap.add_argument("--strict-oom", action="store_true",
                    help="campaign: exit on OOM instead of skipping microbatches")
    from ml.data.real.retrain_sampling import add_sampling_flags
    add_sampling_flags(ap)
    ap.add_argument(
        "--research-config",
        default="",
        help="YAML research experiment spec (model variant M1/M2/…; does not replace --experiment)",
    )
    ap.add_argument(
        "--dry-run-research",
        action="store_true",
        help="resolve research config + dataset hashes; print plan and exit (no training)",
    )
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()

    if args.cuda_launch_blocking:
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    if args.cuda_diagnostics:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    if args.watchdog_timeout_s > 0 and not args.telemetry:
        raise SystemExit("--watchdog-timeout-s requires --telemetry "
                         "(the watchdog runs in the telemetry monitor thread)")

    repo_root = Path(__file__).resolve().parents[1]
    if getattr(args, "research_config", ""):
        from ml.training.research.trainer_integration import resolve_research_dataset_paths

        try:
            mcsv, sjson, dver, inv, _gates = resolve_research_dataset_paths(
                Path(args.research_config), repo_root
            )
        except ValueError as exc:
            raise SystemExit("research dataset gate: %s" % exc) from exc
        args._manifest_csv = mcsv
        args._split_json = sjson
        args._dataset_version = dver
        args._b0_inventory = inv
    else:
        args._manifest_csv = MANIFEST_CSV
        args._split_json = SPLIT_JSON
        args._dataset_version = "REAL_S1_V1"
        args._b0_inventory = None

    if not args._manifest_csv.exists():
        raise SystemExit("missing manifest %s" % args._manifest_csv)
    if not args._split_json.exists():
        raise SystemExit("missing split %s" % args._split_json)
    if args.epochs == 0:
        args.epochs = 25 if args.tiny else 30
    if args.dry_run_research and not args.research_config:
        raise SystemExit("--dry-run-research requires --research-config")

    rows = available_rows(args._manifest_csv, split_json=args._split_json, strict=True)
    split_data = json.loads(args._split_json.read_text(encoding="utf-8"))
    split_map = {}
    for split_name, sample_ids in split_data["splits"].items():
        for sid in sample_ids:
            split_map[sid] = split_name.upper()

    if not rows:
        raise SystemExit("no downloaded rows in %s" % args._manifest_csv)

    if args.dry_run_research:
        from ml.training.research.trainer_integration import (
            dry_run_report,
            load_research_yaml,
            merge_research_yaml_into_cfg,
        )

        yaml_doc = load_research_yaml(Path(args.research_config))
        train_n = sum(1 for r in rows if split_map.get(r.sample_id) == "TRAIN")
        val_n = sum(1 for r in rows if split_map.get(r.sample_id) == "VAL")
        stub = {
            "experiment_id": args.experiment,
            "model": {"name": "unet", "in_channels": 2, "base_features": args.base_features},
            "optimizer": args.optimizer,
            "optimizer_param_groups": args.optimizer_param_groups,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "grad_accumulation": args.accum or 1,
        }
        merged = merge_research_yaml_into_cfg(stub, yaml_doc)
        mhash = sha256_file(args._manifest_csv)
        shash = sha256_file(args._split_json)
        print(dry_run_report(args, merged, mhash, shash, train_n, val_n))
        return 0

    diag_smoke = bool(getattr(args, "diagnostic_smoke", False))
    diag_only = diag_smoke or args.diagnostic_one_batch or args.diagnostic_train_then_eval or args.diagnostic_npz_scan
    if diag_smoke:
        root_s = str(getattr(args, "experiments_root", "") or "")
        if "diagnostic" not in root_s.replace("\\", "/").lower():
            raise SystemExit(
                "--diagnostic-smoke requires --experiments-root under an experiments/diagnostic "
                "path (got %r)" % root_s
            )
    if not args.tiny and not diag_only:
        from ml.data.real.training_preflight import check_research_training_inventory

        inv = getattr(args, "_b0_inventory", None) or {}
        exp_open = None
        exp_splits = None
        if inv:
            exp_open = int(inv.get("train_n", 0) + inv.get("val_n", 0) + inv.get("test_n", 0))
            exp_splits = {
                "TRAIN": int(inv["train_n"]),
                "VAL": int(inv["val_n"]),
                "TEST": int(inv["test_n"]),
            }
        pf = check_research_training_inventory(
            args._manifest_csv,
            args._split_json,
            rows=rows,
            split_map=split_map,
            expected_open_set=exp_open,
            expected_split_totals=exp_splits,
            check_class_splits=inv is None,
        )
        print(
            "REAL_S1 training preflight OK: open_set=%d TRAIN=%d VAL=%d"
            % (
                pf["open_set_n"],
                pf["train_val"]["TRAIN"]["n"],
                pf["train_val"]["VAL"]["n"],
            ),
            flush=True,
        )

    if getattr(args, "research_config", ""):
        from ml.training.research.trainer_integration import load_research_yaml

        args._thermal_guard_yaml = load_research_yaml(Path(args.research_config)).get(
            "thermal_guard"
        )
    else:
        args._thermal_guard_yaml = None

    try:
        load_policy(pause_c=args.thermal_pause_c, resume_c=args.thermal_resume_c,
                    emergency_stop_c=args.thermal_emergency_c)  # pacing extras; may be legacy
    except ValueError as exc:
        raise SystemExit("gpu safety: %s" % exc)

    from ml.training.thermal_guard import (
        THERMAL_GUARD_ABORT_EXIT,
        THERMAL_GUARD_SENSOR_EXIT,
        ThermalAbort,
        SensorAbort,
        ThermalPreflightConflict,
        merge_thermal_guard_config,
        thermal_preflight,
    )

    _tg_preflight_cfg = merge_thermal_guard_config(
        getattr(args, "_thermal_guard_yaml", None),
        pause_c=args.thermal_pause_c,
        resume_c=args.thermal_resume_c,
        emergency_c=args.thermal_emergency_c,
    )
    if torch.cuda.is_available() and _tg_preflight_cfg.enabled:
        pf = thermal_preflight(_tg_preflight_cfg)
        if pf.get("conflict"):
            raise SystemExit("thermal_guard preflight conflict: %s" % pf["conflict_reason"])
    campaign_lock = campaign_heartbeat = None
    if getattr(args, "experiments_root", ""):
        set_experiments_dir(Path(args.experiments_root))
    if args.campaign_v2:
        from ml.training.retrain_runtime import JobLock, Heartbeat
        campaign_lock = JobLock(Path("experiments/real_s1") / ".retrain_v2_gpu.lock", args.experiment).acquire()
        campaign_heartbeat = Heartbeat(EXPERIMENTS_DIR / args.experiment).start()
        args._campaign_heartbeat = campaign_heartbeat
    try:
        train_experiment(args, rows, split_map, split_data)
        if args.campaign_v2 and os.environ.get("MARINEX_CONSTRUCT_ONLY") != "1":
            (EXPERIMENTS_DIR / args.experiment / "DONE").write_text(datetime.now(timezone.utc).isoformat())
        return 0
    except ThermalAbort as exc:
        msg = "THERMAL_GUARD ABORT (%s); exit %d" % (exc, THERMAL_GUARD_ABORT_EXIT)
        print(msg, flush=True)
        try:
            with open(EXPERIMENTS_DIR / args.experiment / "logs" / "training.log", "a",
                      encoding="utf-8") as fh:
                fh.write(msg + "\n")
        except Exception:  # noqa: BLE001
            pass
        return THERMAL_GUARD_ABORT_EXIT
    except SensorAbort as exc:
        msg = "THERMAL_GUARD SENSOR ABORT (%s); exit %d" % (exc, THERMAL_GUARD_SENSOR_EXIT)
        print(msg, flush=True)
        return THERMAL_GUARD_SENSOR_EXIT
    except ThermalPreflightConflict as exc:
        raise SystemExit("thermal_guard: %s" % exc) from exc
    except ThermalEmergency as exc:
        msg = "THERMAL EMERGENCY STOP (%s); exit %d -> supervisor cools down and resumes" \
              % (exc, THERMAL_EXIT_CODE)
        print(msg, flush=True)
        try:
            with open(EXPERIMENTS_DIR / args.experiment / "logs" / "training.log", "a",
                      encoding="utf-8") as fh:
                fh.write(msg + "\n")
        except Exception:  # noqa: BLE001
            pass
        return THERMAL_EXIT_CODE
    except Exception as exc:  # noqa: BLE001 -- sidecar then propagate
        write_crash_sidecar(args.experiment, exc, traceback.format_exc())
        raise
    finally:
        if campaign_heartbeat:
            campaign_heartbeat.close()
        if campaign_lock:
            campaign_lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
