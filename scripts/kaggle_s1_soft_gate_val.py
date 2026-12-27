"""Kaggle VAL forensic replay of frozen S1 + VH/VV soft gate.

Self-contained. Reads only the private VAL pack. TEST and Part III are absent
from the pack and are never opened.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib import format as npy_format

BUNDLE_NAME = "MARINeX_S1_soft_gate_VAL.bin"
GRID = np.linspace(0, 1, 10001, dtype=np.float32)
TILE = 256
TARGET_P = 0.6355194326106435
TARGET_R = 0.8105894907129609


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
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_bundle(root: Path) -> Path:
    matches = [p for p in root.rglob(BUNDLE_NAME) if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {BUNDLE_NAME} under {root}, found {len(matches)}")
    return matches[0]


def load_member(npz_path: Path, member: str, dtype=None) -> np.ndarray:
    with zipfile.ZipFile(npz_path) as zf:
        raw = zf.read(member)
    arr = npy_format.read_array(io.BytesIO(raw), allow_pickle=False, max_header_size=10000000)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def valid_mask(img: np.ndarray) -> np.ndarray:
    return ~((img[:, :, 0] == 0) & (img[:, :, 1] == 0))


def normalize_scene(img: np.ndarray, refs: tuple[float, float]) -> np.ndarray:
    img = np.clip(img, -50.0, 10.0).astype(np.float32, copy=False)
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
    x = np.clip(img, -50.0, 10.0).astype(np.float32, copy=False)
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float()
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


def threshold_confusion_counts(y_true, y_prob, thresholds) -> np.ndarray:
    th = np.asarray(thresholds, dtype=np.float32)
    t = np.asarray(y_true).ravel().astype(bool)
    p = np.asarray(y_prob, dtype=np.float32).ravel()
    k = np.searchsorted(th, p, side="right")
    pos_hist = np.bincount(k[t], minlength=th.size + 1)
    neg_hist = np.bincount(k[~t], minlength=th.size + 1)
    tp = np.cumsum(pos_hist[::-1])[::-1][1:]
    fp = np.cumsum(neg_hist[::-1])[::-1][1:]
    n_pos, n_neg = int(t.sum()), int(t.size - t.sum())
    return np.stack([tp, fp, n_pos - tp, n_neg - fp], axis=1).astype(np.int64)


def pixel_metrics(tp, fp, fn, tn) -> dict:
    tp, fp, fn, tn = float(tp), float(fp), float(fn), float(tn)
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


def group(z):
    return z.reshape(8, 256, 8, 256).transpose(0, 2, 1, 3)


def components(pred, fp, mask):
    _, lab = cv2.connectedComponents(fp.astype(np.uint8), connectivity=8)
    area = np.bincount(lab.ravel())[1:]
    buckets = [[int(ix.sum()), int(area[ix].sum())] for ix in (area < 20, (area >= 20) & (area <= 500), area > 500)]
    if mask.any() and fp.any():
        n, lab = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
        hits = np.zeros(n, dtype=bool)
        hits[lab[mask]] = True
        attached = int(hits[lab[fp]].sum())
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[fp]
        bands = np.bincount(np.searchsorted([3.0, 16.0, 64.0], dist), minlength=4).tolist()
    else:
        attached = 0
        bands = [0, 0, 0, int(fp.sum())]
    return buckets, attached, bands


def scene_stats(p, q, mask, invalid):
    before = threshold_confusion_counts(mask, p, np.array([0.5, 0.84], dtype=np.float32))
    cf = threshold_confusion_counts(mask, q, GRID)
    pred = q >= 0.5
    fp = pred & ~mask
    buckets, attached, bands = components(pred, fp, mask)
    tiles = group(invalid).all((2, 3))
    partial = group(invalid).any((2, 3)) & ~tiles

    def tile_stats(ix):
        return [int(ix.sum()), int(group(fp)[ix].sum()), int(group(~mask)[ix].sum())]

    return {
        "raw": before.tolist(),
        "fixed": cf[5000].tolist(),
        "second": cf[8400].tolist(),
        "blank": tile_stats(tiles),
        "partial": tile_stats(partial),
        "clean_tiles": tile_stats(~(tiles | partial)),
        "zero_pixels": [int(fp[invalid].sum()), int((~mask)[invalid].sum())],
        "components": buckets,
        "attached": attached,
        "distance": bands,
        "max_soft": float(q.max()),
    }


def extract_pack(bundle: Path, dest: Path, expected_sha: str | None) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    if expected_sha and sha256_file(bundle) != expected_sha:
        raise RuntimeError("uploaded bundle SHA-256 does not match the pack record")
    with zipfile.ZipFile(bundle) as zf:
        zf.extractall(dest)
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("split") != "VAL" or manifest.get("n_scenes") != 386:
        raise RuntimeError("pack is not the 386-scene VAL pack")
    if manifest.get("test_included") or manifest.get("part_iii_included"):
        raise RuntimeError("pack claims TEST or Part III contents")
    return manifest


def run(input_root: Path, work: Path, expected_sha: str | None = None) -> dict:
    bundle = find_bundle(input_root)
    pack = work / "pack"
    if pack.exists():
        shutil.rmtree(pack)
    manifest = extract_pack(bundle, pack, expected_sha)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    refs = (float(manifest["ref_ch0"]), float(manifest["ref_ch1"]))
    s1 = UNetBaseline(2, 1, 32)
    s1.load_state_dict(torch.load(pack / "weights" / "s1_checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    s1.to(device).eval()
    clf = OilLookalikeClassifier(2, 3)
    clf.load_state_dict(torch.load(pack / "weights" / "classifier_checkpoint_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    clf.to(device).eval()

    rows = list(csv.DictReader((pack / "val_index.csv").open(encoding="utf-8")))
    if len(rows) != 386:
        raise RuntimeError(f"VAL index has {len(rows)} rows")
    products = work / "products"
    products.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        lowered = sample_id.lower()
        if any(tok in lowered for tok in ("test", "locked", "partiii", "13761290")):
            raise RuntimeError(f"refusing forbidden sample {sample_id}")
        img = np.clip(load_member(pack / "cache" / f"{sample_id}.npz", "img.npy", np.float32), -50.0, 10.0)
        mask = load_member(pack / "cache" / f"{sample_id}.npz", "mask.npy").astype(bool)
        prepared = normalize_scene(img, refs)
        prob = reconstruct_map(s1, prepared, device)
        with torch.inference_mode():
            scene = clf(prepare_classifier_input(img)[None].to(device)).softmax(1)[0].cpu().numpy()
        gated = (prob * np.float32(scene[1])).astype(np.float32)
        rec = {"id": sample_id, "label": row["class"], "scene": scene.tolist(), **scene_stats(prob, gated, mask, ~valid_mask(img))}
        records.append(rec)
        (products / f"{i:03}.json").write_text(json.dumps(rec), encoding="utf-8")
        if i == 1 or i % 25 == 0 or i == 386:
            print(f"VAL {i}/386 {sample_id}", flush=True)

    soft50 = np.array([r["fixed"] for r in records], dtype=np.int64).sum(0)
    raw50 = np.array([r["raw"][0] for r in records], dtype=np.int64).sum(0)
    metrics = pixel_metrics(*soft50)
    ungated = pixel_metrics(*raw50)
    by_class = {}
    for label in ("oil", "lookalike", "no_oil"):
        fp = int(sum(r["fixed"][1] for r in records if r["label"] == label))
        by_class[label] = {
            "fp": fp,
            "scenes_with_fp": int(sum(1 for r in records if r["label"] == label and r["fixed"][1] > 0)),
        }
    report = {
        "split": "VAL",
        "n_scenes": 386,
        "test_evaluated": False,
        "device": device,
        "soft_gate_at_0_50": metrics,
        "ungated_s1_at_0_50": ungated,
        "fp_by_class": by_class,
        "target_precision": TARGET_P,
        "target_recall": TARGET_R,
        "precision_abs_diff": abs(metrics["precision"] - TARGET_P),
        "recall_abs_diff": abs(metrics["recall"] - TARGET_R),
        "match_4dp": round(metrics["precision"], 4) == 0.6355 and round(metrics["recall"], 4) == 0.8106,
        "bundle_sha256": sha256_file(bundle),
    }
    (work / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_zip = work / "MARINeX_s1_soft_gate_val_results.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(work / "summary.json", "summary.json")
        for path in sorted(products.glob("*.json")):
            zf.write(path, f"products/{path.name}")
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
