"""Five-fold TRAIN-only OOF scene classifier. No VAL, TEST, or Part III."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.cascade.classifier import build_classifier, fit_oil_threshold, prepare_classifier_input
from ml.cascade.data import SCENE_LABELS, load_scene

OUT = ROOT / "reports" / "oof_2026-12-27"
RUN = ROOT / "experiments" / "runs_new" / "oof_2026-12-27"
TRAIN_TABLE = ROOT / "reports" / "oof_2026-12-27" / "db_compare_products.csv"
CACHE = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data") / "processed" / "sentinel1" / "cache"
CFG_PATH = ROOT / "configs" / "cascade" / "real_s1_v1.yaml"
ACCESS = OUT / "access_log.txt"
PREREG = OUT / "PRE_REGISTRATION_OOF.md"
GPU_CAP_S = 3 * 3600
PAUSE_C = 86.0
RESUME_C = 80.0
STOP_C = 95.0
DUP = {"R8346860_oil_00357.tif": "R8346860_oil_00356.tif"}


def log_access(path: Path) -> None:
    text = str(path).lower()
    if any(tok in text for tok in ("13761290", "partiii", "part iii", "/val", "\\val", "locked_test")):
        raise RuntimeError(f"refusing forbidden path {path}")
    with ACCESS.open("a", encoding="utf-8") as fh:
        fh.write(f"{path}\t{path.parent}\n")


def log(msg: str) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (RUN / "train.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def gpu_temp() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return float(out.stdout.strip().splitlines()[0])


def free_gb() -> float:
    return shutil.disk_usage("C:/").free / (1024 ** 3)


def thermal_check(state: dict) -> None:
    if free_gb() < 5:
        raise RuntimeError("disk below 5 GB")
    if state["gpu_s"] >= GPU_CAP_S:
        raise RuntimeError("GPU time above 3 hours")
    temp = gpu_temp()
    state["max_temp"] = max(state["max_temp"], temp)
    if temp > STOP_C:
        raise RuntimeError(f"GPU temperature {temp} C above 95 C")
    if temp >= PAUSE_C:
        log(f"thermal pause at {temp} C")
        t0 = time.time()
        while True:
            time.sleep(5)
            temp = gpu_temp()
            state["max_temp"] = max(state["max_temp"], temp)
            if temp > STOP_C:
                raise RuntimeError(f"GPU temperature {temp} C above 95 C")
            if temp < RESUME_C:
                break
        paused = time.time() - t0
        state["pause_s"] += paused
        log(f"thermal resume at {temp} C after {paused:.0f}s")


def load_train():
    log_access(TRAIN_TABLE)
    by = {}
    with TRAIN_TABLE.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["source"] != "REAL_S1_TRAIN":
                continue
            by[row["product"]] = row["klass"]
    if len(by) != 1798:
        raise RuntimeError(f"TRAIN expected 1798, got {len(by)}")
    ids, labels, groups, tensors = [], [], [], []
    for sample_id in sorted(by):
        path = CACHE / f"{sample_id}.npz"
        log_access(path)
        img, _ = load_scene(path)
        ids.append(sample_id)
        labels.append(SCENE_LABELS[by[sample_id]])
        groups.append(DUP.get(sample_id, sample_id))
        tensors.append(prepare_classifier_input(img, "vh_vv").half())
    return ids, np.array(labels), np.array(groups), torch.stack(tensors)


def fold_auc(labels: np.ndarray, proba: np.ndarray) -> float:
    look = labels != 0
    y = (labels[look] == 1).astype(np.uint8)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, proba[look, 1]))


def main() -> int:
    if not PREREG.is_file():
        raise RuntimeError("PRE_REGISTRATION_OOF.md must exist before training")
    if (RUN / "oof_predictions.csv").exists():
        raise RuntimeError("OOF outputs already exist; refusing to overwrite")
    log_access(CFG_PATH)
    log_access(PREREG)
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this OOF run")
    device = torch.device("cuda")
    torch.manual_seed(int(cfg["seed"]))
    np.random.seed(int(cfg["seed"]))
    log("load TRAIN only")
    ids, labels, groups, tensors = load_train()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.full((len(ids), 3), np.nan, dtype=np.float64)
    fold_rows = []
    state = {"gpu_s": 0.0, "pause_s": 0.0, "max_temp": gpu_temp()}
    batch = int(cfg["classifier"]["batch_size"])
    epochs = int(cfg["classifier"]["epochs"])
    for fold, (tr, te) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups), start=1):
        fold_dir = RUN / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=False)
        model = build_classifier("vh_vv").to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["classifier"]["lr"]), weight_decay=float(cfg["classifier"]["weight_decay"]))
        counts = torch.bincount(torch.tensor(labels[tr]), minlength=3).float()
        weights = counts.sum() / (3 * counts.clamp_min(1))
        lossfn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
        t_fold = time.time()
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(tr)).numpy()
            perm = tr[perm]
            loss_sum = 0.0
            for start in range(0, len(perm), batch):
                state["gpu_s"] = state.get("gpu_done_s", 0.0) + (time.time() - t_fold)
                thermal_check(state)
                inds = perm[start : start + batch]
                xb = tensors[inds].float().to(device)
                yb = torch.tensor(labels[inds], device=device)
                if torch.rand(()) < 0.5:
                    xb = xb.flip(-1)
                if torch.rand(()) < 0.5:
                    xb = xb.flip(-2)
                opt.zero_grad()
                loss = lossfn(model(xb), yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"fold {fold} epoch {epoch} nonfinite loss")
                loss.backward()
                opt.step()
                loss_sum += float(loss.item()) * len(inds)
            rec = {"epoch": epoch, "train_loss": loss_sum / len(tr)}
            history.append(rec)
            log(f"fold {fold} epoch {epoch} loss {rec['train_loss']:.6f} gpu_h {state['gpu_s']/3600:.3f}")
        model.eval()
        preds = []
        with torch.inference_mode():
            for start in range(0, len(te), batch):
                state["gpu_s"] = state.get("gpu_done_s", 0.0) + (time.time() - t_fold)
                thermal_check(state)
                inds = te[start : start + batch]
                preds.append(model(tensors[inds].float().to(device)).softmax(1).cpu().numpy())
        proba = np.concatenate(preds)
        oof[te] = proba
        elapsed = time.time() - t_fold
        state["gpu_done_s"] = state.get("gpu_done_s", 0.0) + elapsed
        state["gpu_s"] = state["gpu_done_s"]
        auc = fold_auc(labels[te], proba)
        payload = {"model_state_dict": model.state_dict(), "mode": "vh_vv", "epoch": epochs, "fold": fold, "config": cfg}
        torch.save(payload, fold_dir / "checkpoint_final.pt")
        (fold_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(tr)),
                "n_held": int(len(te)),
                "oil_vs_lookalike_auroc": auc,
                "gpu_seconds": elapsed,
                "final_train_loss": history[-1]["train_loss"],
            }
        )
        log(f"fold {fold} done auc={auc:.6f} seconds={elapsed:.1f}")
        del model
        torch.cuda.empty_cache()
    if not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF predictions")
    with (RUN / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "label", "group", "p_no_oil", "p_oil", "p_lookalike", "fold"])
        writer.writeheader()
        fold_of = np.full(len(ids), -1)
        for fold, (_, te) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups), start=1):
            fold_of[te] = fold
        for i, sample_id in enumerate(ids):
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "label": int(labels[i]),
                    "group": groups[i],
                    "p_no_oil": float(oof[i, 0]),
                    "p_oil": float(oof[i, 1]),
                    "p_lookalike": float(oof[i, 2]),
                    "fold": int(fold_of[i]),
                }
            )
    fit = fit_oil_threshold(labels, oof[:, 1])
    result = {
        "folds": fold_rows,
        "threshold": fit,
        "in_sample_threshold": 0.12860147655010223,
        "threshold_minus_in_sample": float(fit["threshold"]) - 0.12860147655010223,
        "gpu_seconds": state["gpu_s"],
        "pause_seconds": state["pause_s"],
        "max_temp_c": state["max_temp"],
        "val_scored": False,
        "test_opened": False,
        "part_iii_opened": False,
    }
    (RUN / "oof_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log("DONE " + json.dumps({"threshold": fit, "gpu_seconds": state["gpu_s"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
