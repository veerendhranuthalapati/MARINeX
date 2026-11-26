"""
Phase 0.9 — Full SOS Sentinel VV-only controlled training (seed 42).

Does not invoke real_s1_train or modify smoke / dual-pol artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import MASK_POLICY_VERSION, SosSentinelVvDataset, load_sos_pairs
from ml.evaluation.metrics import compute_pixel_metrics_masked, confusion_counts_masked, pixel_metrics_from_counts
from ml.losses.masked_segmentation import masked_bce_dice
from ml.models.registry import build_model
from ml.utils.gpu_safety import (
    THERMAL_EXIT_CODE,
    GpuSafetyWatcher,
    ThermalEmergency,
    assert_training_allowed,
    is_emergency_latched,
    load_policy,
    read_gpu_temp_once,
    wait_temp_stable,
)

EXP_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42"
CUDA_SMOKE_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_cuda_smoke_phase09"
SMOKE_CKPT = ROOT / "experiments" / "ml_v2" / "sos_vv_smoke" / "checkpoint_smoke.pt"
SMOKE_CKPT_SHA = "92728baf72745eeddf5fa0e694d499463b40b9f20e916b51acaa4a59875a8a52"
REPORT_PATH = ROOT / "docs" / "ML_V2_PHASE09_TRAINING_REPORT.md"

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 6
BATCH_SIZE = 2
WORKERS = 0
BASE_FEATURES = 32


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def capture_rng_state() -> dict:
    st: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def restore_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch_cpu = st["torch"]
    if isinstance(torch_cpu, torch.Tensor):
        torch_cpu = torch_cpu.detach().cpu().to(torch.uint8)
    torch.set_rng_state(torch_cpu)
    if torch.cuda.is_available() and "cuda" in st:
        cuda_states = st["cuda"]
        if cuda_states and isinstance(cuda_states[0], torch.Tensor):
            cuda_states = [t.detach().cpu().to(torch.uint8) for t in cuda_states]
        torch.cuda.set_rng_state_all(cuda_states)


def preflight() -> Dict[str, Any]:
    pol = load_policy()
    temp = read_gpu_temp_once()
    info: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mask_policy_version": MASK_POLICY_VERSION,
        "gpu_policy": pol.as_dict(),
        "gpu_temp_c": temp,
        "cuda_available": torch.cuda.is_available(),
        "marinex_data_root": os.environ.get("MARINEX_DATA_ROOT", ""),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        free_b, total_b = torch.cuda.mem_get_info()
        info["vram_total_mib"] = round(total_b / (1024**2), 1)
        info["vram_free_mib"] = round(free_b / (1024**2), 1)
    train = load_sos_pairs("train")
    val = load_sos_pairs("val")
    info["sos_train_count"] = len(train)
    info["sos_val_count"] = len(val)
    info["sos_inventory_ok"] = len(train) == 3354 and len(val) == 839
    if SMOKE_CKPT.is_file():
        info["smoke_checkpoint_sha256"] = sha256_file(SMOKE_CKPT)
        info["smoke_checkpoint_verified"] = info["smoke_checkpoint_sha256"] == SMOKE_CKPT_SHA
    else:
        info["smoke_checkpoint_verified"] = False
    procs = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    info["gpu_compute_processes"] = procs.stdout.strip() or "(none)"
    info["cuda_ready_temp"] = temp is not None and temp <= pol.resume_c
    return info


def atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def threshold_curve(
    prob_chunks: List[np.ndarray],
    true_chunks: List[np.ndarray],
    valid_chunks: List[np.ndarray],
    thresholds: np.ndarray,
) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for thr in thresholds:
        tp = fp = fn = tn = 0.0
        for prob, yt, valid in zip(prob_chunks, true_chunks, valid_chunks):
            v = valid.astype(bool)
            t = yt[v].astype(bool)
            p = (prob[v] >= thr).astype(bool)
            c = confusion_counts_masked(yt, p, valid)
            tp += c["tp"]
            fp += c["fp"]
            fn += c["fn"]
            tn += c["tn"]
        m = pixel_metrics_from_counts(tp, fp, fn, tn)
        out.append({"threshold": float(thr), **{k: m[k] for k in ("precision", "recall", "dice", "iou")}})
    return out


@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    watcher: Optional[GpuSafetyWatcher],
) -> Dict[str, Any]:
    model.eval()
    losses: List[float] = []
    prob_chunks: List[np.ndarray] = []
    true_chunks: List[np.ndarray] = []
    valid_chunks: List[np.ndarray] = []
    for batch in loader:
        if watcher:
            watcher.check()
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        v = batch["valid"].to(device)
        logits = model(x)
        loss = masked_bce_dice(logits, y, v)
        losses.append(float(loss.item()))
        prob = torch.sigmoid(logits).cpu().numpy()
        for i in range(prob.shape[0]):
            prob_chunks.append(prob[i, 0])
            true_chunks.append(y[i, 0].cpu().numpy())
            valid_chunks.append(v[i, 0].cpu().numpy())
    # aggregate metrics at default threshold 0.5
    tp = fp = fn = tn = 0.0
    for prob, yt, valid in zip(prob_chunks, true_chunks, valid_chunks):
        pred = (prob >= 0.5).astype(np.float32)
        c = confusion_counts_masked(yt, pred, valid)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
        tn += c["tn"]
    base = pixel_metrics_from_counts(tp, fp, fn, tn)
    # PR-AUC on subsampled valid pixels
    v_all = np.concatenate([v.ravel() for v in valid_chunks])
    t_all = np.concatenate([t.ravel() for t in true_chunks])
    p_all = np.concatenate([p.ravel() for p in prob_chunks])
    m = compute_pixel_metrics_masked(
        t_all.reshape(-1, 1),
        (p_all >= 0.5).astype(np.float32).reshape(-1, 1),
        v_all.reshape(-1, 1),
        y_prob=p_all.reshape(-1, 1),
    )
    thr_grid = np.arange(0.05, 0.96, 0.05)
    curve = threshold_curve(prob_chunks, true_chunks, valid_chunks, thr_grid)
    return {
        "loss_mean": float(np.mean(losses)),
        "metrics_at_0.5": {**base, "pr_auc": m.get("pr_auc"), "foreground_prevalence": m.get("foreground_prevalence")},
        "threshold_curve": curve,
        "n_batches": len(loader),
    }


def run_training(resume: bool) -> Dict[str, Any]:
    set_seed(SEED)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints = EXP_DIR / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    train_pairs = load_sos_pairs("train")
    val_pairs = load_sos_pairs("val")
    manifest = {
        "train": [{"sample_id": p.sample_id} for p in train_pairs],
        "val": [{"sample_id": p.sample_id} for p in val_pairs],
        "sensor": "sentinel_only",
        "mask_policy_version": MASK_POLICY_VERSION,
    }
    (EXP_DIR / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cfg = {
        "experiment_id": "SOS_VV_BASELINE_SEED42",
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "workers": WORKERS,
        "amp": False,
        "model": {"name": "unet", "in_channels": 1, "base_features": BASE_FEATURES},
        "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
        "scheduler": "cosine_annealing",
        "loss": "masked_bce + 0.5 * masked_dice",
        "evaluation_scope": "PATCH_LEVEL_SOS_VALIDATION",
    }
    (EXP_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    events_path = EXP_DIR / "thermal_events.jsonl"
    lock_path = EXP_DIR / "training.lock"

    def _write_state(paused: bool, extra: Optional[dict] = None) -> None:
        body = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "paused": paused,
            "latched": is_emergency_latched(),
        }
        if extra:
            body.update(extra)
        (EXP_DIR / "thermal_state.json").write_text(json.dumps(body, indent=2), encoding="utf-8")

    lock_path.write_text(json.dumps({"pid": os.getpid(), "started": datetime.now(timezone.utc).isoformat()}))
    device = torch.device("cuda")
    model = build_model("unet", in_channels=1, num_classes=1, base_features=BASE_FEATURES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    watcher = GpuSafetyWatcher(load_policy(), events_path=events_path)
    _write_state(False, {"phase": "training", "status": "RUNNING"})

    train_ds = SosSentinelVvDataset(train_pairs, seed=SEED, augment=False)
    val_ds = SosSentinelVvDataset(val_pairs, seed=SEED, augment=False)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS)

    start_epoch = 0
    best_val = float("inf")
    best_epoch = -1
    patience_left = PATIENCE
    history: List[Dict[str, Any]] = []
    ckpt_last = checkpoints / "checkpoint_last.pt"
    ckpt_best = checkpoints / "checkpoint_best.pt"

    resume_step_skip = 0
    steps_per_epoch = len(train_dl)

    def make_checkpoint_payload(epoch_idx: int, step_in_epoch: int) -> dict:
        return {
            "format": "sos_vv_baseline_v1",
            "epoch": epoch_idx,
            "step_in_epoch": step_in_epoch,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": capture_rng_state(),
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "patience_left": patience_left,
            "config": cfg,
        }

    if resume and ckpt_last.is_file():
        state = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "rng" in state:
            restore_rng_state(state["rng"])
        ckpt_epoch = int(state["epoch"])
        ckpt_step = int(state.get("step_in_epoch", 0) or 0)
        best_val = float(state.get("best_val_loss", best_val))
        best_epoch = int(state.get("best_epoch", best_epoch))
        patience_left = int(state.get("patience_left", PATIENCE))
        history_path = EXP_DIR / "epoch_history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            hist_best = min(history, key=lambda r: float(r["val_loss"]))
            if float(hist_best["val_loss"]) <= best_val:
                best_val = float(hist_best["val_loss"])
                best_epoch = int(hist_best["epoch"])
        if 0 < ckpt_step < steps_per_epoch:
            start_epoch = ckpt_epoch
            resume_step_skip = ckpt_step
            print(f"[resume] mid-epoch epoch {start_epoch + 1} step {ckpt_step + 1}/{steps_per_epoch}, best_val={best_val:.4f}")
        else:
            start_epoch = ckpt_epoch + 1
            print(f"[resume] from epoch {start_epoch + 1} (epoch {ckpt_epoch} complete), best_val={best_val:.4f}")

    progress_path = EXP_DIR / "train_progress.json"
    train_log_path = EXP_DIR / "logs" / "training.log"
    train_log_path.parent.mkdir(parents=True, exist_ok=True)
    paused_flag = {"v": False}
    run_cursor = {"epoch": start_epoch, "step": 0}

    def on_pause(active: bool) -> None:
        paused_flag["v"] = active
        _write_state(active, {"phase": "training", "status": "PAUSED" if active else "RUNNING"})

    def on_pause_tick(info: dict) -> None:
        _write_state(True, {
            "phase": "training",
            "status": "PAUSED",
            "temp_c": info.get("temp_c"),
            "cooldown_elapsed_s": info.get("cooldown_elapsed_s"),
            "cooldown_required_s": info.get("cooldown_required_s"),
            "pause_elapsed_s": info.get("pause_elapsed_s"),
        })

    watcher.on_pause_state = on_pause
    watcher.on_pause_tick = on_pause_tick

    def flush_progress(
        epoch: int,
        step: int,
        loss_value: Optional[float],
        *,
        phase: str = "train",
    ) -> None:
        paused = paused_flag["v"]
        body = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "epoch": epoch,
            "step_in_epoch": step,
            "steps_per_epoch": steps_per_epoch,
            "max_epochs": MAX_EPOCHS,
            "last_loss": loss_value,
            "phase": phase,
            "thermal_pauses": watcher.pauses,
            "thermal_paused_s": round(watcher.paused_s, 1),
            "paused": paused,
            "pid": os.getpid(),
        }
        progress_path.write_text(json.dumps(body, indent=2), encoding="utf-8")

    def _read_json_file(path: Path, default):
        if not path.is_file():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default

    def train_log_line(msg: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat()} {msg}\n"
        with train_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(msg, flush=True)

    t0 = time.time()
    stop_reason = "max_epochs"
    batches_to_skip = resume_step_skip
    try:
        for epoch in range(start_epoch, MAX_EPOCHS):
            epoch_t0 = time.time()
            run_cursor["epoch"] = epoch
            train_log_line(f"epoch {epoch + 1}/{MAX_EPOCHS} start")
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model.train()
            train_losses: List[float] = []
            grad_max = 0.0
            step_in_epoch = batches_to_skip if batches_to_skip else 0
            skip_left = batches_to_skip
            batches_to_skip = 0
            for batch in train_dl:
                if skip_left > 0:
                    skip_left -= 1
                    continue
                watcher.check()
                vf = batch["valid_fraction"]
                vf = float(min(vf)) if isinstance(vf, (list, tuple)) else float(vf.min())
                if vf <= 0.01:
                    continue
                x = batch["image"].to(device)
                y = batch["mask"].to(device)
                v = batch["valid"].to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = masked_bce_dice(logits, y, v)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite train loss at epoch {epoch}")
                loss.backward()
                gmax = max(
                    (p.grad.abs().max().item() for p in model.parameters() if p.grad is not None),
                    default=0.0,
                )
                grad_max = max(grad_max, gmax)
                opt.step()
                lv = float(loss.item())
                train_losses.append(lv)
                step_in_epoch += 1
                run_cursor["step"] = step_in_epoch
                if step_in_epoch == 1 or step_in_epoch % 10 == 0 or step_in_epoch == steps_per_epoch:
                    flush_progress(epoch, step_in_epoch, lv)
                    train_log_line(
                        f"epoch {epoch + 1}/{MAX_EPOCHS} step {step_in_epoch}/{steps_per_epoch} "
                        f"loss={lv:.4f} pauses={watcher.pauses}"
                    )

            scheduler.step()
            val_out = validate_epoch(model, val_dl, device, watcher)
            val_loss = val_out["loss_mean"]
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
                "val_loss": val_loss,
                "lr": float(opt.param_groups[0]["lr"]),
                "grad_max": grad_max,
                "epoch_seconds": round(time.time() - epoch_t0, 2),
                "gpu_temp_c": watcher.max_temp,
                "thermal_pauses": watcher.pauses,
                "thermal_paused_s": round(watcher.paused_s, 1),
                "vram_peak_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                if torch.cuda.is_available()
                else None,
                **{f"val_{k}": v for k, v in val_out["metrics_at_0.5"].items()},
            }
            history.append(row)
            (EXP_DIR / "epoch_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            with (EXP_DIR / "history.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(history)

            payload = make_checkpoint_payload(epoch, steps_per_epoch)
            atomic_torch_save(payload, ckpt_last)

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                patience_left = PATIENCE
                atomic_torch_save({**payload, "val_metrics": val_out["metrics_at_0.5"]}, ckpt_best)
            else:
                patience_left -= 1
                if patience_left <= 0:
                    stop_reason = f"early_stopping (patience {PATIENCE}, no val_loss improve since epoch {best_epoch})"
                    break

            print(
                f"epoch {epoch}: train_loss={row['train_loss']:.4f} val_loss={val_loss:.4f} "
                f"dice={val_out['metrics_at_0.5'].get('dice', 0):.4f} gpu_max={watcher.max_temp}C"
            )
            batches_to_skip = 0
    except ThermalEmergency as e:
        stop_reason = f"thermal_emergency: {e}"
        _write_state(False, {"status": "EMERGENCY_STOP", "error": str(e)})
        try:
            ep = int(run_cursor["epoch"])
            st = int(run_cursor.get("step") or 0)
            if st > 0:
                atomic_torch_save(make_checkpoint_payload(ep, st), ckpt_last)
                train_log_line(f"emergency checkpoint saved epoch {ep + 1} step {st}")
        except Exception as exc:  # noqa: BLE001
            print("emergency checkpoint failed:", exc)
    finally:
        if lock_path.is_file():
            try:
                lock_path.unlink()
            except OSError:
                pass
        watcher.close()

    duration_s = time.time() - t0
    hashes = {
        "checkpoint_last_sha256": sha256_file(ckpt_last) if ckpt_last.is_file() else None,
        "checkpoint_best_sha256": sha256_file(ckpt_best) if ckpt_best.is_file() else None,
    }
    result = {
        "status": "completed" if not stop_reason.startswith("thermal_emergency") else "thermal_stopped",
        "stop_reason": stop_reason,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs_ran": len(history),
        "duration_s": round(duration_s, 1),
        "watcher_stats": watcher.stats(),
        "checkpoint_hashes": hashes,
        "history": history,
    }
    if events_path.is_file():
        result["thermal_events_path"] = str(events_path)
    (EXP_DIR / "training_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_cuda_smoke() -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "ml_v2_phase08_sos_smoke_train.py"),
        "--require-cuda",
        "--reuse-manifest",
        "--exp-dir",
        str(CUDA_SMOKE_DIR),
    ]
    print("[cuda-smoke]", " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    log = {
        "exit_code": proc.returncode,
        "duration_s": round(time.time() - t0, 2),
        "stdout_tail": proc.stdout[-4000:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-2000:] if proc.stderr else "",
        "output_dir": str(CUDA_SMOKE_DIR),
    }
    if CUDA_SMOKE_DIR.joinpath("train_log.json").is_file():
        log["train_log"] = json.loads(CUDA_SMOKE_DIR.joinpath("train_log.json").read_text(encoding="utf-8"))
    log["passed"] = proc.returncode == 0
    return log


def write_report(preflight: Dict[str, Any], cuda_smoke: Optional[Dict[str, Any]], train: Optional[Dict[str, Any]]) -> None:
    lines = [
        "# ML V2 Phase 0.9 — SOS VV-only controlled training",
        "",
        "## Preflight",
        f"- SOS inventory: train **{preflight.get('sos_train_count')}** val **{preflight.get('sos_val_count')}** "
        f"(ok={preflight.get('sos_inventory_ok')})",
        f"- Smoke checkpoint verified: **{preflight.get('smoke_checkpoint_verified')}**",
        f"- GPU temp at start: **{preflight.get('gpu_temp_c')}°C** (ready ≤ **{preflight['gpu_policy']['resume_c']}°C**)",
        f"- Policy pause/resume/emergency: **{preflight['gpu_policy']['pause_c']}** / "
        f"**{preflight['gpu_policy']['resume_c']}** / **{preflight['gpu_policy']['emergency_stop_c']}°C** "
        f"(`configs/gpu_safety.yaml` unchanged)",
        f"- GPU compute processes: `{preflight.get('gpu_compute_processes')}`",
        "",
        "## CUDA smoke (Phase 0.9)",
    ]
    if cuda_smoke is None:
        lines.append("- **NOT RUN** — GPU not ready at launch (temperature above resume threshold).")
    else:
        lines.append(f"- Pass: **{cuda_smoke.get('passed')}**; exit **{cuda_smoke.get('exit_code')}**")
        lines.append(f"- Artifacts: `{cuda_smoke.get('output_dir')}`")
        if cuda_smoke.get("train_log", {}).get("checks"):
            lines.append(f"- Checks: `{json.dumps(cuda_smoke['train_log']['checks'])}`")
    lines.extend(["", "## Full training (`experiments/ml_v2/sos_vv_baseline_seed42/`)"])
    if train is None:
        lines.append("- **NOT STARTED** (awaiting CUDA readiness and/or smoke pass).")
    else:
        lines.extend(
            [
                f"- Status: **{train.get('status')}**",
                f"- Stop reason: {train.get('stop_reason')}",
                f"- Best epoch: **{train.get('best_epoch')}** (val_loss **{train.get('best_val_loss'):.4f}**)",
                f"- Epochs logged: **{train.get('epochs_ran')}**; duration **{train.get('duration_s')}s**",
                f"- Checkpoint hashes: `{json.dumps(train.get('checkpoint_hashes'), indent=2)}`",
                f"- Thermal: `{json.dumps(train.get('watcher_stats'), indent=2)}`",
            ]
        )
        if train.get("history"):
            last = train["history"][-1]
            lines.append(
                f"- Last-epoch val (patch-level, thr=0.5, masked): dice **{last.get('val_dice')}**, "
                f"precision **{last.get('val_precision')}**, recall **{last.get('val_recall')}**, "
                f"IoU **{last.get('val_iou')}**, PR-AUC **{last.get('val_pr_auc')}**"
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "- Metrics are **PATCH-LEVEL SOS validation** only; not scene-independent or geographic generalisation.",
            "- REAL_S1 precision threshold 0.70 is **not** assumed applicable.",
            "- **Production readiness:** NO. Dual-pol production model unchanged.",
            "",
            "_Generated " + datetime.now(timezone.utc).isoformat() + "_",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Resume from checkpoint_last.pt")
    ap.add_argument("--skip-cuda-smoke", action="store_true", help="Internal: training only (smoke already passed)")
    ap.add_argument(
        "--skip-launch-wait",
        action="store_true",
        help="Skip 10-minute GPU stability wait (restart only; cuda_smoke.json must exist)",
    )
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    try:
        assert_training_allowed()
    except SystemExit as exc:
        print(exc)
        return THERMAL_EXIT_CODE

    pf = preflight()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
    print(json.dumps(pf, indent=2))

    pol = load_policy()
    events_path = EXP_DIR / "thermal_events.jsonl"
    if not pf["sos_inventory_ok"] or not pf.get("smoke_checkpoint_verified"):
        write_report(pf, None, None)
        print("PREFLIGHT FAILED: inventory or smoke checkpoint")
        return 1

    if args.preflight_only:
        write_report(pf, None, None)
        return 0 if pf["cuda_ready_temp"] else 3

    if not args.resume and not args.skip_launch_wait:
        try:
            stable_t = wait_temp_stable(pol, events_path=events_path)
            pf["launch_stable_completed_c"] = stable_t
            pf["launch_stable_s"] = pol.launch_stable_s
            (EXP_DIR / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
        except ThermalEmergency as exc:
            write_report(pf, None, None)
            print("LAUNCH ABORT:", exc)
            return THERMAL_EXIT_CODE

    cuda_smoke = None
    train_result = None
    if not args.skip_cuda_smoke and not args.resume:
        cuda_smoke = run_cuda_smoke()
        (EXP_DIR / "cuda_smoke.json").write_text(json.dumps(cuda_smoke, indent=2), encoding="utf-8")
        if not cuda_smoke["passed"]:
            write_report(pf, cuda_smoke, None)
            print("CUDA SMOKE FAILED — full training not started")
            return 4

    train_result = run_training(resume=args.resume)
    write_report(pf, cuda_smoke, train_result)
    print("Training complete:", EXP_DIR)
    if train_result.get("status") == "thermal_stopped":
        return THERMAL_EXIT_CODE
    if train_result.get("status") != "completed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
