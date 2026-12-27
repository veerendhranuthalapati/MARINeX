"""Kaggle region filter on frozen S1 + VH/VV soft gate.

TRAIN fits the region model and freezes the cutoff. VAL is scored once after
that freeze. TEST and Part III are absent and never opened.

Review hardening (2026-12-27):
- Region features use scene-median shifted, clipped backscatter (matching
  ``ml/cascade/region_mining.py`` and v1 ``run_regions.py``); ``valid_mask``
  and ``OilLookalikeClassifier`` still receive raw clipped dB backscatter.
- ``mined`` cutoff calibration uses nested grouped OOF inside each outer fold
  so outer fold weights never depend on held-out predictions.
- Preflight validates expected shard names, byte sizes, SHA-256 digests, and
  disjoint 1,798 TRAIN / 386 VAL coverage before GPU inference starts.
- Per-shard feature caches allow resume if a Kaggle session restarts.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pickle
import shutil
import time
import zipfile
from pathlib import Path

# Bind single GPU before importing/initializing CUDA when Kaggle attaches T4 x2.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
if os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0].strip()

import cv2
import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib import format as npy_format
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

cv2.setNumThreads(1)

PROTOCOL = "region_soft_gate_2026-12-27_v2"
META_NAME = "MARINeX_REGION_META.bin"
TRAIN_PREFIX = "MARINeX_REGION_TRAIN_"
VAL_NAME = "MARINeX_S1_soft_gate_VAL.bin"
EXPECTED_SHARDS_FILE = "expected_shards.json"
RECORDED_SOFT_P = 0.6355194549960044
RECORDED_SOFT_R = 0.8105894907129609
TILE = 256
CUT = 0.50
MIN_REGION = 10
RETENTION = 0.996
SEED = 42
DUP = {"R8346860_oil_00357.tif": "R8346860_oil_00356.tif"}
FEATURES = [
    "log_area", "fill", "elongation", "edge", "mean_score", "peak_score",
    "score_sd", "core_fraction", "invalid_fraction",
]
for _ch in ("VH", "VV", "VH_minus_VV"):
    FEATURES.extend([_ch + s for s in ("_mean", "_sd", "_contrast", "_tile_sd")])


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNetBaseline(nn.Module):
    def __init__(self, in_channels=2, num_classes=1, base_features=32):
        super().__init__()
        bf = base_features
        self.inc = DoubleConv(in_channels, bf)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(bf, bf * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(bf * 2, bf * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(bf * 4, bf * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(bf * 8, bf * 16))
        self.up1 = nn.ConvTranspose2d(bf * 16, bf * 8, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(bf * 16, bf * 8)
        self.up2 = nn.ConvTranspose2d(bf * 8, bf * 4, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(bf * 8, bf * 4)
        self.up3 = nn.ConvTranspose2d(bf * 4, bf * 2, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(bf * 4, bf * 2)
        self.up4 = nn.ConvTranspose2d(bf * 2, bf, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(bf * 2, bf)
        self.outc = nn.Conv2d(bf, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.conv_up1(torch.cat([self.up1(x5), x4], 1))
        x = self.conv_up2(torch.cat([self.up2(x), x3], 1))
        x = self.conv_up3(torch.cat([self.up3(x), x2], 1))
        x = self.conv_up4(torch.cat([self.up4(x), x1], 1))
        return self.outc(x)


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
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse(sample_id: str) -> None:
    lowered = sample_id.lower()
    if any(tok in lowered for tok in ("test", "locked", "partiii", "13761290")):
        raise RuntimeError(f"refusing forbidden sample {sample_id}")


def find_one(root: Path, name: str) -> Path:
    matches = [p for p in root.rglob(name) if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {name} under {root}, found {len(matches)}")
    return matches[0]


def find_train_shards(root: Path) -> list[Path]:
    shards = sorted(p for p in root.rglob(f"{TRAIN_PREFIX}*.bin") if p.is_file())
    if not shards:
        raise FileNotFoundError(f"no {TRAIN_PREFIX}*.bin under {root}")
    return shards


def load_npy_bytes(raw: bytes, dtype=None) -> np.ndarray:
    arr = npy_format.read_array(io.BytesIO(raw), allow_pickle=False, max_header_size=10000000)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def load_cache_bytes(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        img = load_npy_bytes(zf.read("img.npy"), np.float32)
        mask = load_npy_bytes(zf.read("mask.npy"))
    img = np.clip(img, -50.0, 10.0)
    if img.shape != (2048, 2048, 2) or mask.shape != (2048, 2048):
        raise ValueError(f"unexpected cache shapes {img.shape} {mask.shape}")
    if not np.isfinite(img).all():
        raise FloatingPointError("nonfinite image in cache")
    return img, mask.astype(bool)


def valid_mask(img: np.ndarray) -> np.ndarray:
    return ~((img[:, :, 0] == 0) & (img[:, :, 1] == 0))


def normalize_scene(img: np.ndarray, refs: tuple[float, float]) -> np.ndarray:
    valid = valid_mask(img)
    if not valid.any():
        raise ValueError("scene has no valid pixels")
    out = np.array(img, dtype=np.float32, copy=True)
    for c, ref in enumerate(refs):
        med = float(np.median(img[:, :, c][valid]))
        out[:, :, c][valid] = out[:, :, c][valid] - np.float32(med) + np.float32(ref)
        out[:, :, c][~valid] = np.float32(ref)
    return np.clip(out, -50.0, 10.0)


def prepare_classifier_input(img: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
    t = (t.clamp(-50, 10) + 50) / 60
    return F.interpolate(t, size=(256, 256), mode="area")[0]


@torch.inference_mode()
def reconstruct_map(model, img: np.ndarray, device: str) -> np.ndarray:
    tiles = img.reshape(8, TILE, 8, TILE, 2).transpose(0, 2, 1, 3, 4).reshape(64, TILE, TILE, 2)
    x = torch.from_numpy(np.ascontiguousarray(tiles)).permute(0, 3, 1, 2)
    maps = []
    for chunk in x.split(8 if device == "cuda" else 4):
        maps.append(torch.sigmoid(model(chunk.to(device))).squeeze(1).cpu().numpy())
    return np.concatenate(maps).reshape(8, 8, TILE, TILE).transpose(0, 2, 1, 3).reshape(2048, 2048).astype(np.float32)


def confusion(mask: np.ndarray, pred: np.ndarray) -> np.ndarray:
    tp = int(np.logical_and(pred, mask).sum())
    fp = int(np.logical_and(pred, ~mask).sum())
    fn = int(np.logical_and(~pred, mask).sum())
    tn = int(np.logical_and(~pred, ~mask).sum())
    return np.array([tp, fp, fn, tn], dtype=np.int64)


def pixel_metrics(counts: np.ndarray) -> dict:
    tp, fp, fn, tn = [float(x) for x in counts]
    return {
        "precision": tp / max(tp + fp, 1e-7),
        "recall": tp / max(tp + fn, 1e-7),
        "dice": (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-7),
        "iou": tp / max(tp + fp + fn, 1e-7),
        "tp_pixels": int(tp),
        "fp_pixels": int(fp),
        "fn_pixels": int(fn),
        "tn_pixels": int(tn),
    }


def grid(a: np.ndarray) -> np.ndarray:
    tail = a.shape[2:]
    return a.reshape(8, TILE, 8, TILE, *tail).swapaxes(1, 2).reshape(64, TILE, TILE, *tail)


def components(x, prob, valid, threshold):
    """Extract 8-connected components (>= MIN_REGION) inside one 256x256 tile.

    ``x`` is scene-median shifted, clipped backscatter; ``valid`` is derived
    from the raw image prior to invalid-pixel filling.
    """
    binary = (prob >= np.float32(threshold)).astype(np.uint8)
    if not binary.any():
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.flatnonzero(stats[1:, 4] >= MIN_REGION) + 1
    if not len(keep):
        return None
    left, top, width, height, area = stats[keep].T.astype(np.int64)
    pos = np.flatnonzero(binary)
    lab = labels.ravel()[pos]

    def mean(values):
        return np.bincount(lab, weights=values, minlength=n)[keep] / area

    def std(values, mu):
        return np.sqrt(np.maximum(mean(values ** 2) - mu ** 2, 0))

    p = prob.ravel()[pos].astype(float)
    peak = np.zeros(n)
    np.maximum.at(peak, lab, p)
    edge = (left == 0) | (top == 0) | (left + width == TILE) | (top + height == TILE)
    cols = [
        np.log1p(area),
        area / (width * height),
        np.minimum(width, height) / np.maximum(width, height),
        edge,
        mean(p),
        peak[keep],
        std(p, mean(p)),
        mean(p >= 0.95),
        mean(~valid.ravel()[pos]),
    ]
    for ch in (x[..., 0], x[..., 1], x[..., 0] - x[..., 1]):
        values = ch.ravel()[pos].astype(float)
        mu = mean(values)
        # Context relative to local 33 x 33 boxes in shifted, clipped backscatter.
        local = cv2.blur(ch, (33, 33)).ravel()[pos]
        cols.extend([mu, std(values, mu), mu - mean(local), np.full(len(keep), np.std(ch))])
    features = np.column_stack(cols).astype(np.float32)
    if features.shape != (len(area), len(FEATURES)) or not np.isfinite(features).all():
        raise RuntimeError("bad region features")
    return features, area, (pos, lab, keep)


def extract_scene(prepared, gated, valid, mask):
    """Extract tile-local candidate features and TP/FP counts for one 2048x2048 product."""
    tiles = list(map(grid, [prepared, gated, valid, mask]))
    feats, counts, locations = [], [], []
    for tile_idx, (x, p, v, y) in enumerate(zip(*tiles)):
        result = components(x, p, v, CUT)
        if result is None:
            continue
        f, area, (pos, lab, keep) = result
        tp = np.bincount(lab, weights=y.ravel()[pos], minlength=int(lab.max()) + 1)[keep].astype(np.int64)
        if not ((0 <= tp) & (tp <= area)).all():
            raise RuntimeError("invalid component overlap counts")
        feats.append(f)
        counts.append(np.column_stack((tp, area - tp)))
        locations.append(np.column_stack((np.full(len(tp), tile_idx, dtype=np.int64), keep.astype(np.int64))))
    if not feats:
        return (
            np.empty((0, len(FEATURES)), np.float32),
            np.empty((0, 2), np.int64),
            np.empty((0, 2), np.int64),
        )
    return np.vstack(feats), np.vstack(counts), np.vstack(locations)


def _train_et(features, purity, weight, ix, trees):
    return ExtraTreesRegressor(
        n_estimators=trees, min_samples_leaf=5, max_depth=14,
        max_features=0.75, random_state=SEED, n_jobs=2,
    ).fit(features[ix], purity[ix], sample_weight=weight[ix])


def _select_hard_negatives(oof_scores, purity, weight):
    neg = np.flatnonzero(purity == 0)
    if not len(neg):
        raise RuntimeError("no zero-overlap negatives available for mining")
    order = neg[np.argsort(-oof_scores[neg] * weight[neg], kind="stable")]
    hard = order[: max(1, len(neg) // 5)]
    hard = hard[oof_scores[hard] > 0]
    if not len(hard):
        raise RuntimeError("no hard negatives found")
    return hard


def fit_regions_and_oof(features, counts, parents):
    """Fit full-TRAIN region/mined models and leak-free grouped OOF scores.

    The control ``region`` cutoff uses 5-fold GroupKFold OOF.
    The ``mined`` cutoff uses nested grouped OOF: inside each outer training
    fold, an inner GroupKFold selects the hard negatives using only that outer
    training fold before boosting weights and predicting the held-out fold.
    """
    area = counts.sum(1)
    purity = counts[:, 0] / np.maximum(area, 1)
    weight = np.sqrt(area).clip(max=100)
    n_groups = len(np.unique(parents))
    if n_groups < 5 or not (purity > 0).any() or not (purity == 0).any():
        raise RuntimeError("TRAIN candidates are not usable")

    # Outer 5-fold OOF for control model + full-TRAIN hard-negative mining.
    oof = np.full(len(area), np.nan)
    mined_oof = np.full(len(area), np.nan)
    outer_splits = list(GroupKFold(5).split(features, groups=parents))
    for fold_num, (fit, held) in enumerate(outer_splits, start=1):
        if set(parents[fit]).intersection(parents[held]):
            raise RuntimeError("group leak in outer region folds")
        oof[held] = _train_et(features, purity, weight, fit, 48).predict(features[held])

        # Nested inner grouped OOF strictly within ``fit`` for leak-free mined_oof.
        fit_parents = parents[fit]
        fit_purity = purity[fit]
        fit_weight = weight[fit]
        n_inner = min(5, len(np.unique(fit_parents)))
        if n_inner < 2:
            raise RuntimeError(f"outer fold {fold_num} has too few groups for inner OOF")
        inner_oof = np.full(len(fit), np.nan)
        for ifit, iheld in GroupKFold(n_inner).split(features[fit], groups=fit_parents):
            if set(fit_parents[ifit]).intersection(fit_parents[iheld]):
                raise RuntimeError("group leak in inner region folds")
            inner_oof[iheld] = _train_et(features, purity, weight, fit[ifit], 48).predict(features[fit[iheld]])
        if not np.isfinite(inner_oof).all():
            raise RuntimeError(f"incomplete inner OOF in outer fold {fold_num}")
        hard_local = _select_hard_negatives(inner_oof, fit_purity, fit_weight)
        boosted_fit = weight.copy()
        boosted_fit[fit[hard_local]] *= 4
        mined_oof[held] = _train_et(features, purity, boosted_fit, fit, 48).predict(features[held])
        print(f"region OOF fold {fold_num}/5 done (inner_hard={len(hard_local)})", flush=True)

    if not np.isfinite(oof).all() or not np.isfinite(mined_oof).all():
        raise RuntimeError("incomplete region OOF scores")

    hard = _select_hard_negatives(oof, purity, weight)
    boosted = weight.copy()
    boosted[hard] *= 4
    ix = np.arange(len(area))
    models = {
        "region": _train_et(features, purity, weight, ix, 128),
        "mined": _train_et(features, purity, boosted, ix, 128),
    }
    return models, hard, oof, mined_oof


def freeze_cutoff(scores, counts, baseline_tp) -> float:
    if baseline_tp <= 0 or not np.isfinite(scores).all():
        raise RuntimeError("cannot freeze cutoff")
    if not (0 < counts[:, 0].sum() <= baseline_tp):
        raise RuntimeError("region TP counts exceed baseline")
    order = np.argsort(scores, kind="stable")
    lost = np.cumsum(counts[order, 0], dtype=np.int64)
    i = int(np.searchsorted(lost, int((1 - RETENTION) * baseline_tp), side="right"))
    cutoff = float(scores[order[i]]) if i < len(order) else 1.0
    if counts[scores < cutoff, 0].sum() > (1 - RETENTION) * baseline_tp:
        raise RuntimeError("cutoff retention failed")
    return cutoff


def reject_counts(before, rejected) -> np.ndarray:
    drop_tp, drop_fp = rejected.sum(axis=0) if len(rejected) else (0, 0)
    after = np.asarray(before, dtype=np.int64) + np.array([-drop_tp, -drop_fp, drop_tp, drop_fp])
    if after.min() < 0 or after.sum() != int(np.sum(before)):
        raise RuntimeError("reject counts broke the confusion table")
    return after


def load_models(meta_dir: Path, device: str):
    manifest = json.loads((meta_dir / "manifest.json").read_text(encoding="utf-8"))
    refs = (float(manifest["ref_ch0"]), float(manifest["ref_ch1"]))
    s1 = UNetBaseline(2, 1, 32)
    s1.load_state_dict(torch.load(meta_dir / "weights" / "s1_checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    clf = OilLookalikeClassifier(2, 3)
    clf.load_state_dict(torch.load(meta_dir / "weights" / "classifier_checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    return manifest, refs, s1.to(device).eval(), clf.to(device).eval()


def scene_forward(s1, clf, img, refs, device):
    """Run frozen S1 on shifted scene and frozen classifier on raw clipped scene."""
    valid = valid_mask(img)
    prepared = normalize_scene(img, refs)
    prob = reconstruct_map(s1, prepared, device)
    with torch.inference_mode():
        scene = clf(prepare_classifier_input(img)[None].to(device)).softmax(1)[0].cpu().numpy()
    gated = (prob * np.float32(scene[1])).astype(np.float32)
    return prepared, valid, gated, scene


def preflight_verify(meta_dir: Path, train_bins: list[Path], val_bin: Path, train_index: dict, verify_sha: bool = True):
    """Fail fast before GPU inference if any shard or VAL pack is missing/corrupt."""
    expected_path = meta_dir / EXPECTED_SHARDS_FILE
    by_name = {p.name: p for p in train_bins}
    shard_records = []
    if expected_path.is_file():
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        exp_shards = expected["train_shards"]
        exp_names = [s["file"] for s in exp_shards]
        if sorted(by_name) != sorted(exp_names):
            missing = sorted(set(exp_names) - set(by_name))
            extra = sorted(set(by_name) - set(exp_names))
            raise RuntimeError(f"TRAIN shard mismatch: missing={missing} extra={extra}")
        ordered_bins = [by_name[name] for name in exp_names]
        for s in exp_shards:
            p = by_name[s["file"]]
            if p.stat().st_size != int(s["bytes"]):
                raise RuntimeError(f"size mismatch on {p.name}: got {p.stat().st_size}, expected {s['bytes']}")
            digest = sha256_file(p) if verify_sha else None
            if verify_sha and digest != s["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {p.name}: got {digest}, expected {s['sha256']}")
            shard_records.append({"file": p.name, "bytes": p.stat().st_size, "sha256": digest or s["sha256"]})
            print(f"verified {p.name} ({p.stat().st_size} bytes)", flush=True)

        exp_val = expected.get("val_pack")
        if exp_val:
            if val_bin.stat().st_size != int(exp_val["bytes"]):
                raise RuntimeError(f"size mismatch on {val_bin.name}: got {val_bin.stat().st_size}, expected {exp_val['bytes']}")
            val_sha = sha256_file(val_bin) if verify_sha else exp_val["sha256"]
            if verify_sha and val_sha != exp_val["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {val_bin.name}: got {val_sha}, expected {exp_val['sha256']}")
            print(f"verified {val_bin.name} ({val_bin.stat().st_size} bytes)", flush=True)
        else:
            val_sha = sha256_file(val_bin) if verify_sha else None
    else:
        ordered_bins = sorted(train_bins)
        for p in ordered_bins:
            shard_records.append({"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p) if verify_sha else None})
        val_sha = sha256_file(val_bin) if verify_sha else None

    # Fast central-directory check confirming exact 1,798 unique TRAIN IDs and zero forbidden names.
    seen = set()
    for p in ordered_bins:
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if n.startswith("cache/") and n.endswith(".npz")]
            if not names:
                raise RuntimeError(f"empty shard {p.name}")
            for n in names:
                sample_id = Path(n).name[: -len(".npz")]
                refuse(sample_id)
                if sample_id in seen:
                    raise RuntimeError(f"duplicate TRAIN id across shards: {sample_id}")
                if sample_id not in train_index:
                    raise RuntimeError(f"TRAIN shard {p.name} has unknown id {sample_id}")
                seen.add(sample_id)
    if seen != set(train_index):
        missing = sorted(set(train_index) - seen)
        raise RuntimeError(f"TRAIN shards missing {len(missing)} scenes, first={missing[:5]}")

    with zipfile.ZipFile(val_bin) as zf:
        val_manifest = json.loads(zf.read("manifest.json"))
        if val_manifest.get("split") != "VAL" or val_manifest.get("n_scenes") != 386:
            raise RuntimeError("VAL pack is not the 386-scene pack")
        if val_manifest.get("test_included") or val_manifest.get("part_iii_included"):
            raise RuntimeError("VAL pack claims TEST or Part III contents")
        val_ids = {Path(n).name[: -len(".npz")] for n in zf.namelist() if n.startswith("cache/") and n.endswith(".npz")}
        for sample_id in val_ids:
            refuse(sample_id)
        if len(val_ids) != 386 or not val_ids.isdisjoint(seen):
            raise RuntimeError("VAL pack count mismatch or TRAIN/VAL overlap")

    # Confirm frozen model weights in META match VAL pack.
    meta_manifest = json.loads((meta_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in ("s1_sha256", "classifier_sha256", "scene_norm_sha256"):
        if meta_manifest[key] != val_manifest[key]:
            raise RuntimeError(f"frozen weight mismatch between META and VAL for {key}")
    print("preflight passed: 1798 unique TRAIN, 386 unique VAL, 0 overlap, weights match", flush=True)
    return ordered_bins, shard_records, val_sha


def _extract_or_load_shard(path: Path, rec: dict, s1, clf, refs, device, train_index, cache_dir: Path, done_so_far: int):
    sig = rec.get("sha256") or f"{path.name}:{rec['bytes']}"
    cached = cache_dir / f"{path.stem}.npz"
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as z:
            if str(z["signature"]) == sig:
                ids = z["ids"].astype(str).tolist()
                print(f"resumed {path.name} ({len(ids)} scenes)", flush=True)
                return (
                    z["features"], z["counts"], z["locations"], z["parents"].astype(str),
                    z["sample_ids"].astype(str), z["train_base"], ids,
                )

    feats, counts, locations, parents, sample_ids = [], [], [], [], []
    shard_base = np.zeros(4, dtype=np.int64)
    seen = []
    with zipfile.ZipFile(path) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith("cache/") and n.endswith(".npz"))
        for n in names:
            sample_id = Path(n).name[: -len(".npz")]
            refuse(sample_id)
            if sample_id not in train_index:
                raise RuntimeError(f"TRAIN shard has unknown id {sample_id}")
            img, mask = load_cache_bytes(zf.read(n))
            prepared, valid, gated, _ = scene_forward(s1, clf, img, refs, device)
            shard_base += confusion(mask, gated >= np.float32(CUT))
            f, c, loc = extract_scene(prepared, gated, valid, mask)
            if len(f):
                feats.append(f)
                counts.append(c)
                locations.append(loc)
                grp = DUP.get(sample_id, sample_id)
                parents.extend([grp] * len(f))
                sample_ids.extend([sample_id] * len(f))
            seen.append(sample_id)
            idx = done_so_far + len(seen)
            if idx == 1 or idx % 50 == 0 or idx == 1798:
                print(f"TRAIN {idx}/1798 {sample_id}", flush=True)

    f_arr = np.vstack(feats) if feats else np.empty((0, len(FEATURES)), np.float32)
    c_arr = np.vstack(counts) if counts else np.empty((0, 2), np.int64)
    l_arr = np.vstack(locations) if locations else np.empty((0, 2), np.int64)
    p_arr = np.array(parents, dtype="U64")
    s_arr = np.array(sample_ids, dtype="U64")
    id_arr = np.array(seen, dtype="U64")
    tmp = cached.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, signature=sig, features=f_arr, counts=c_arr, locations=l_arr,
        parents=p_arr, sample_ids=s_arr, train_base=shard_base, ids=id_arr,
    )
    tmp.replace(cached)
    return f_arr, c_arr, l_arr, p_arr, s_arr, shard_base, seen


def run(input_root: Path, work: Path, *, device: str | None = None, verify_sha: bool = True) -> dict:
    t0 = time.monotonic()
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        device = "cuda"
    work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work).free < 1 * 1024**3:
        raise RuntimeError("need at least 1 GiB free in working directory")

    meta_bin = find_one(input_root, META_NAME)
    val_bin = find_one(input_root, VAL_NAME)
    train_bins = find_train_shards(input_root)
    meta_dir = work / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(meta_bin) as zf:
        zf.extractall(meta_dir)
    manifest, refs, s1, clf = load_models(meta_dir, device)
    if manifest.get("split_fit") != "TRAIN" or manifest.get("n_train") != 1798:
        raise RuntimeError("meta pack is not the 1798-scene TRAIN pack")
    train_index = {row["sample_id"]: row for row in csv.DictReader((meta_dir / "train_index.csv").open(encoding="utf-8-sig"))}
    if len(train_index) != 1798:
        raise RuntimeError("TRAIN index is incomplete")

    ordered_bins, shard_records, val_sha = preflight_verify(meta_dir, train_bins, val_bin, train_index, verify_sha=verify_sha)
    meta_sha = sha256_file(meta_bin)

    # Confirm CUDA/model forward sanity before starting the full pass.
    with torch.inference_mode():
        probe = s1(torch.zeros(1, 2, TILE, TILE, device=device))
        if not torch.isfinite(probe).all():
            raise RuntimeError("S1 forward probe returned nonfinite values")
        cprobe = clf(torch.zeros(1, 2, TILE, TILE, device=device))
        if not torch.isfinite(cprobe).all():
            raise RuntimeError("classifier forward probe returned nonfinite values")

    cache_dir = work / "_train_shards"
    cache_dir.mkdir(parents=True, exist_ok=True)
    feats, counts, locations, parents, sample_ids = [], [], [], [], []
    train_base = np.zeros(4, dtype=np.int64)
    seen = []
    for path, rec in zip(ordered_bins, shard_records):
        f_arr, c_arr, l_arr, p_arr, s_arr, sb, ids = _extract_or_load_shard(
            path, rec, s1, clf, refs, device, train_index, cache_dir, len(seen),
        )
        train_base += sb
        seen.extend(ids)
        if len(f_arr):
            feats.append(f_arr)
            counts.append(c_arr)
            locations.append(l_arr)
            parents.append(p_arr)
            sample_ids.append(s_arr)
    if sorted(seen) != sorted(train_index):
        raise RuntimeError("TRAIN shards do not match the TRAIN index")

    features = np.vstack(feats)
    region_counts = np.vstack(counts)
    region_locs = np.vstack(locations)
    parent_ids = np.concatenate(parents)
    region_sample_ids = np.concatenate(sample_ids)

    models, hard, oof, mined_oof = fit_regions_and_oof(features, region_counts, parent_ids)
    rules = {}
    for name, scores in (("region", oof), ("mined", mined_oof)):
        models[name].n_jobs = 1
        cut = freeze_cutoff(scores, region_counts, int(train_base[0]))
        rules[name] = {
            "cutoff": cut,
            "removed_tp": int(region_counts[scores < cut, 0].sum()),
            "removed_fp": int(region_counts[scores < cut, 1].sum()),
            "oof_tp_lost_fraction": float(region_counts[scores < cut, 0].sum() / max(int(train_base[0]), 1)),
        }
        print(f"frozen {name} cutoff {cut:.6f} (removed_tp={rules[name]['removed_tp']}, removed_fp={rules[name]['removed_fp']})", flush=True)

    # Save TRAIN-only hard negatives list.
    with (work / "hard_negatives.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["sample_id", "label", "tile_idx", "component", "tp_pixels", "fp_pixels", "oof_purity"],
        )
        writer.writeheader()
        for row_idx in hard:
            sid = str(region_sample_ids[row_idx])
            writer.writerow({
                "sample_id": sid,
                "label": train_index[sid]["class"],
                "tile_idx": int(region_locs[row_idx, 0]),
                "component": int(region_locs[row_idx, 1]),
                "tp_pixels": int(region_counts[row_idx, 0]),
                "fp_pixels": int(region_counts[row_idx, 1]),
                "oof_purity": float(oof[row_idx]),
            })

    frozen = {
        "protocol": PROTOCOL,
        "pixel_cut": CUT,
        "retention": RETENTION,
        "region_feature_input": "scene_median_shifted_clipped",
        "nested_mined_oof": True,
        "component_scope": "tile_256x256_8connected_min10",
        "feature_order": FEATURES,
        "train_soft_gate": pixel_metrics(train_base),
        "n_candidates": int(len(features)),
        "n_hard": int(len(hard)),
        "rules": rules,
        "val_scored": False,
    }
    (work / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    with (work / "filters.pkl").open("wb") as fh:
        pickle.dump(models, fh)
    model_sha = sha256_file(work / "filters.pkl")

    # Score all 386 VAL products exactly once after freeze.
    with zipfile.ZipFile(val_bin) as zf:
        val_manifest = json.loads(zf.read("manifest.json"))
        if val_manifest.get("split") != "VAL" or val_manifest.get("n_scenes") != 386:
            raise RuntimeError("VAL pack is not the 386-scene pack")
        val_index = {row["sample_id"]: row for row in csv.DictReader(io.StringIO(zf.read("val_index.csv").decode("utf-8-sig")))}
        rows = []
        names = sorted(n for n in zf.namelist() if n.startswith("cache/") and n.endswith(".npz"))
        if len(names) != 386:
            raise RuntimeError(f"VAL pack has {len(names)} caches")
        for i, name in enumerate(names, start=1):
            sample_id = Path(name).name[: -len(".npz")]
            refuse(sample_id)
            img, mask = load_cache_bytes(zf.read(name))
            prepared, valid, gated, scene = scene_forward(s1, clf, img, refs, device)
            base = confusion(mask, gated >= np.float32(CUT))
            f, c, _ = extract_scene(prepared, gated, valid, mask)
            rec = {
                "sample_id": sample_id,
                "label": val_index[sample_id]["class"],
                "scene_oil": float(scene[1]),
                "regions_scored": int(len(f)),
            }
            rec.update({f"soft_{k}": int(v) for k, v in zip(("tp", "fp", "fn", "tn"), base)})
            for arm, model in models.items():
                after = base
                removed = 0
                if len(f):
                    scores = model.predict(f)
                    if not np.isfinite(scores).all():
                        raise RuntimeError(f"nonfinite {arm} scores on {sample_id}")
                    drop = scores < rules[arm]["cutoff"]
                    after = reject_counts(base, c[drop])
                    removed = int(drop.sum())
                rec.update({f"{arm}_{k}": int(v) for k, v in zip(("tp", "fp", "fn", "tn"), after)})
                rec[f"{arm}_removed"] = removed
            rows.append(rec)
            if i == 1 or i % 25 == 0 or i == 386:
                print(f"VAL {i}/386 {sample_id}", flush=True)

    with (work / "per_product.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    gt_per = np.array([r["soft_tp"] + r["soft_fn"] for r in rows], dtype=np.int64)
    small_mask = (gt_per > 0) & (gt_per < np.median(gt_per[gt_per > 0]))
    labels_arr = np.array([r["label"] for r in rows])

    def arm_stats(arm: str) -> dict:
        mat = np.array([[r[f"{arm}_tp"], r[f"{arm}_fp"], r[f"{arm}_fn"], r[f"{arm}_tn"]] for r in rows], dtype=np.int64)
        m = pixel_metrics(mat.sum(0))
        m["small_recall"] = float(pixel_metrics(mat[small_mask].sum(0))["recall"]) if small_mask.any() else float("nan")
        m["fp_by_class"] = {cls: int(mat[labels_arr == cls, 1].sum()) for cls in ("oil", "lookalike", "no_oil")}
        m["regions_removed"] = 0 if arm == "soft" else int(sum(r[f"{arm}_removed"] for r in rows))
        return m

    comparison = []
    base_metrics = arm_stats("soft")
    comparison.append({"arm": "soft", **base_metrics})
    for arm in ("region", "mined"):
        metrics = arm_stats(arm)
        comparison.append({
            "arm": arm,
            **metrics,
            "precision_delta": metrics["precision"] - base_metrics["precision"],
            "recall_delta": metrics["recall"] - base_metrics["recall"],
            "dice_delta": metrics["dice"] - base_metrics["dice"],
            "iou_delta": metrics["iou"] - base_metrics["iou"],
            "screen_pass": bool(metrics["precision"] >= base_metrics["precision"] + 0.05 and metrics["recall"] >= 0.80),
        })

    repro_p_diff = abs(base_metrics["precision"] - RECORDED_SOFT_P)
    repro_r_diff = abs(base_metrics["recall"] - RECORDED_SOFT_R)
    repro_check = {
        "recorded_precision": RECORDED_SOFT_P,
        "recorded_recall": RECORDED_SOFT_R,
        "precision_abs_diff": repro_p_diff,
        "recall_abs_diff": repro_r_diff,
        "match_4dp": round(base_metrics["precision"], 4) == 0.6355 and round(base_metrics["recall"], 4) == 0.8106,
    }
    if repro_p_diff > 0.005 or repro_r_diff > 0.005:
        raise RuntimeError(f"VAL soft-gate baseline mismatch: {repro_check}")

    elapsed = time.monotonic() - t0
    frozen["val_scored"] = True
    (work / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    report = {
        "protocol": PROTOCOL,
        "split_fit": "TRAIN",
        "split_score": "VAL",
        "n_train": 1798,
        "n_val": 386,
        "test_opened": False,
        "part_iii_opened": False,
        "elapsed_seconds": elapsed,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "versions": {
            "torch": str(torch.__version__),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "cv2": cv2.__version__,
        },
        "soft_gate_repro_check": repro_check,
        "frozen": frozen,
        "comparison": comparison,
        "meta_sha256": meta_sha,
        "val_sha256": val_sha,
        "shard_sha256s": shard_records,
    }
    (work / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    complete = {
        "protocol": PROTOCOL,
        "elapsed_seconds": elapsed,
        "n_train": 1798,
        "n_val": 386,
        "model_sha256": model_sha,
        "test_opened": False,
        "part_iii_opened": False,
        "members": ["summary.json", "frozen.json", "per_product.csv", "hard_negatives.csv", "filters.pkl", "COMPLETE.json"],
    }
    (work / "COMPLETE.json").write_text(json.dumps(complete, indent=2), encoding="utf-8")
    out_zip = work / "MARINeX_region_soft_gate_results.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in complete["members"]:
            zf.write(work / name, name)
    with zipfile.ZipFile(out_zip) as zf:
        if zf.testzip() is not None:
            raise RuntimeError("result zip CRC check failed")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    input_root = Path(os.environ.get("MARINEX_KAGGLE_INPUT", "/kaggle/input"))
    work = Path(os.environ.get("MARINEX_KAGGLE_WORK", "/kaggle/working"))
    verify_sha = os.environ.get("MARINEX_SKIP_FULL_SHA", "0") != "1"
    run(input_root, work, verify_sha=verify_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
