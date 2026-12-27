"""Kaggle TRAIN-only five-fold OOF scene classifier.

Self-contained. The pack contains TRAIN tensors only. VAL, TEST, and Part III
are not present and are never scored.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BUNDLE_NAME = "MARINeX_OOF_TRAIN.bin"
SEED = 42
EPOCHS = 6
BATCH = 4
LR = 0.0003
WEIGHT_DECAY = 0.0001


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        return residual + x


class OilLookalikeClassifier(nn.Module):
    def __init__(self, in_channels=2, num_classes=3, dims=(32, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4), nn.BatchNorm2d(dims[0]))
        self.stage1 = nn.Sequential(ConvNeXtBlock(dims[0]), ConvNeXtBlock(dims[0]))
        self.down1 = nn.Sequential(nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2), nn.BatchNorm2d(dims[1]))
        self.stage2 = nn.Sequential(ConvNeXtBlock(dims[1]), ConvNeXtBlock(dims[1]))
        self.down2 = nn.Sequential(nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2), nn.BatchNorm2d(dims[2]))
        self.stage3 = nn.Sequential(ConvNeXtBlock(dims[2]), ConvNeXtBlock(dims[2]))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(dims[2], 64), nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(64, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.fc(self.pool(x).flatten(1))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_bundle(root: Path) -> Path:
    matches = [p for p in root.rglob(BUNDLE_NAME) if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {BUNDLE_NAME} under {root}, found {len(matches)}")
    return matches[0]


def fit_oil_threshold(labels, oil_proba, max_lookalike_flag=0.20) -> dict:
    labels = np.asarray(labels)
    oil_proba = np.asarray(oil_proba, dtype=np.float64)
    look = labels == 2
    oil = labels == 1
    candidates = np.unique(np.concatenate([[0.0], oil_proba, [1.0]]))
    for thr in candidates:
        flag = float((oil_proba[look] >= thr).mean()) if look.any() else 0.0
        rec = float((oil_proba[oil] >= thr).mean()) if oil.any() else 0.0
        if flag <= max_lookalike_flag:
            return {
                "threshold": float(thr),
                "lookalike_flag_rate": flag,
                "oil_recall": rec,
                "rule": "lowest_threshold_lookalike_flag_le_0.20",
            }
    best = None
    for thr in candidates:
        flag = float((oil_proba[look] >= thr).mean()) if look.any() else 0.0
        rec = float((oil_proba[oil] >= thr).mean()) if oil.any() else 0.0
        score = rec - flag
        if best is None or score > best["score"]:
            best = {
                "threshold": float(thr),
                "lookalike_flag_rate": flag,
                "oil_recall": rec,
                "score": score,
                "rule": "max_oil_recall_minus_lookalike_flag",
            }
    return best


def fold_auc(labels, proba) -> float:
    look = labels != 0
    y = (labels[look] == 1).astype(np.uint8)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, proba[look, 1]))


def run(input_root: Path, work: Path, expected_sha: str | None = None) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    bundle = find_bundle(input_root)
    if expected_sha and sha256_file(bundle) != expected_sha:
        raise RuntimeError("uploaded bundle SHA-256 does not match the pack record")
    pack = work / "pack"
    if pack.exists():
        shutil.rmtree(pack)
    pack.mkdir(parents=True)
    with zipfile.ZipFile(bundle) as zf:
        zf.extractall(pack)
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("split") != "TRAIN" or manifest.get("n_scenes") != 1798:
        raise RuntimeError("pack is not the 1798-scene TRAIN pack")
    if manifest.get("val_included") or manifest.get("test_included") or manifest.get("part_iii_included"):
        raise RuntimeError("pack claims VAL, TEST, or Part III contents")

    blob = np.load(pack / "train_tensors.npz")
    ids = blob["sample_id"].astype(str)
    labels = blob["label"].astype(np.int64)
    groups = blob["group"].astype(str)
    tensors = torch.from_numpy(blob["tensor"].astype(np.float32))
    if len(ids) != 1798 or tensors.shape[1:] != (2, 256, 256):
        raise RuntimeError("unexpected TRAIN tensor pack")

    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full((len(ids), 3), np.nan, dtype=np.float64)
    fold_rows = []
    fold_of = np.full(len(ids), -1)
    for fold, (tr, te) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups), start=1):
        model = OilLookalikeClassifier(2, 3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        counts = torch.bincount(torch.tensor(labels[tr]), minlength=3).float()
        weights = counts.sum() / (3 * counts.clamp_min(1))
        lossfn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
        history = []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            perm = torch.randperm(len(tr)).numpy()
            perm = tr[perm]
            loss_sum = 0.0
            for start in range(0, len(perm), BATCH):
                inds = perm[start : start + BATCH]
                xb = tensors[inds].to(device)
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
            print(f"fold {fold} epoch {epoch} loss {rec['train_loss']:.6f}", flush=True)
        model.eval()
        preds = []
        with torch.inference_mode():
            for start in range(0, len(te), BATCH):
                inds = te[start : start + BATCH]
                preds.append(model(tensors[inds].to(device)).softmax(1).cpu().numpy())
        proba = np.concatenate(preds)
        oof[te] = proba
        fold_of[te] = fold
        auc = fold_auc(labels[te], proba)
        fold_dir = work / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "fold": fold, "epoch": EPOCHS}, fold_dir / "checkpoint_final.pt")
        (fold_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        fold_rows.append({"fold": fold, "n_train": int(len(tr)), "n_held": int(len(te)), "oil_vs_lookalike_auroc": auc})
        print(f"fold {fold} done auc={auc:.6f}", flush=True)
        del model
        torch.cuda.empty_cache()

    if not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF predictions")
    with (work / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "label", "group", "p_no_oil", "p_oil", "p_lookalike", "fold"])
        writer.writeheader()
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
    report = {
        "split": "TRAIN",
        "n_scenes": 1798,
        "folds": fold_rows,
        "threshold": fit,
        "val_scored": False,
        "test_opened": False,
        "part_iii_opened": False,
        "bundle_sha256": sha256_file(bundle),
    }
    (work / "oof_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_zip = work / "MARINeX_oof_train_results.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(work / "oof_metrics.json", "oof_metrics.json")
        zf.write(work / "oof_predictions.csv", "oof_predictions.csv")
        for fold in range(1, 6):
            zf.write(work / f"fold_{fold}" / "checkpoint_final.pt", f"fold_{fold}/checkpoint_final.pt")
            zf.write(work / f"fold_{fold}" / "history.json", f"fold_{fold}/history.json")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    input_root = Path(os.environ.get("MARINEX_KAGGLE_INPUT", "/kaggle/input"))
    work = Path(os.environ.get("MARINEX_KAGGLE_WORK", "/kaggle/working"))
    expected = os.environ.get("MARINEX_BUNDLE_SHA") or None
    run(input_root, work, expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
