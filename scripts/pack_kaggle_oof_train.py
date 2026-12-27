"""Pack TRAIN-only classifier tensors for private Kaggle OOF training.

VAL, TEST, and Part III are never read. Full 2048 caches are not copied.
Encoding runs in short subprocess batches so a native cache-read crash can
resume from the last flushed scene.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data")
CACHE = DATA / "processed" / "sentinel1" / "cache"
INDEX = DATA / "processed" / "sentinel1" / "cache_index.csv"
OUT = DATA / "kaggle_staging" / "oof_train_2026-12-27"
BUNDLE = OUT / "MARINeX_OOF_TRAIN.bin"
MEMMAP = OUT / "train_tensors.f16.mmap"
PROGRESS = OUT / "encode_progress.json"
FORBIDDEN = ("test", "locked", "partiii", "13761290")
DUP = {"R8346860_oil_00357.tif": "R8346860_oil_00356.tif"}
RUNNER = ROOT / "scripts/kaggle_oof_train.py"
N_SCENES = 1798
SHAPE = (N_SCENES, 2, 256, 256)
BATCH = 80
MAX_RETRIES = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse(text: str) -> None:
    lowered = text.lower()
    if any(tok in lowered for tok in FORBIDDEN):
        raise RuntimeError(f"refusing forbidden path or id {text}")


def train_rows() -> list[dict]:
    rows = []
    with INDEX.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["dataset_split"] != "TRAIN":
                continue
            refuse(row["sample_id"])
            rows.append(row)
    rows.sort(key=lambda r: r["sample_id"])
    if len(rows) != N_SCENES:
        raise RuntimeError(f"TRAIN expected {N_SCENES}, got {len(rows)}")
    return rows


def read_progress() -> int:
    if not PROGRESS.is_file():
        return 0
    data = json.loads(PROGRESS.read_text(encoding="utf-8"))
    return int(data.get("encoded", 0))


def write_progress(encoded: int) -> None:
    PROGRESS.write_text(json.dumps({"encoded": encoded, "n_scenes": N_SCENES}, indent=2), encoding="utf-8")


def encode_range(start: int, end: int) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    from ml.cascade.classifier import prepare_classifier_input
    from ml.cascade.data import load_scene

    torch.set_num_threads(1)
    rows = train_rows()
    if start < 0 or end > N_SCENES or start >= end:
        raise RuntimeError(f"bad encode range {start}:{end}")
    OUT.mkdir(parents=True, exist_ok=True)
    if not MEMMAP.is_file() or MEMMAP.stat().st_size != int(np.prod(SHAPE) * 2):
        created = np.memmap(MEMMAP, dtype=np.float16, mode="w+", shape=SHAPE)
        created.flush()
        del created
        write_progress(0)
    mmap = np.memmap(MEMMAP, dtype=np.float16, mode="r+", shape=SHAPE)
    done = start
    for i in range(start, end):
        row = rows[i]
        path = CACHE / f"{row['sample_id']}.npz"
        img, _ = load_scene(path)
        tensor = prepare_classifier_input(img, "vh_vv").detach().cpu().numpy().astype(np.float16)
        if tensor.shape != (2, 256, 256):
            raise RuntimeError(f"unexpected tensor shape {tensor.shape} for {row['sample_id']}")
        mmap[i] = tensor
        mmap.flush()
        done = i + 1
        write_progress(done)
        del img, tensor
        gc.collect()
        if done % 20 == 0 or done == end:
            print(f"encoded {done}/{N_SCENES}", flush=True)
    del mmap
    return 0


def encode_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not MEMMAP.is_file() or MEMMAP.stat().st_size != int(np.prod(SHAPE) * 2):
        mmap = np.memmap(MEMMAP, dtype=np.float16, mode="w+", shape=SHAPE)
        mmap.flush()
        del mmap
        write_progress(0)
    encoded = read_progress()
    print(f"resume from {encoded}/{N_SCENES}", flush=True)
    retries = 0
    while encoded < N_SCENES:
        end = min(encoded + BATCH, N_SCENES)
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--encode", str(encoded), str(end)],
            cwd=str(ROOT),
        )
        encoded_now = read_progress()
        if proc.returncode == 0 and encoded_now >= end:
            encoded = encoded_now
            retries = 0
            continue
        if encoded_now > encoded:
            print(f"batch crashed after {encoded_now}/{N_SCENES}; resuming", flush=True)
            encoded = encoded_now
            retries = 0
            continue
        retries += 1
        print(f"batch {encoded}:{end} failed rc={proc.returncode}; retry {retries}/{MAX_RETRIES}", flush=True)
        if retries >= MAX_RETRIES:
            raise RuntimeError(f"encode stalled at {encoded}/{N_SCENES}")
    if read_progress() != N_SCENES:
        raise RuntimeError("encode progress incomplete")


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--encode":
        return encode_range(int(sys.argv[2]), int(sys.argv[3]))

    if shutil.disk_usage(DATA).free < 6 * 1024**3:
        raise RuntimeError("need at least 6 GB free to pack TRAIN tensors")
    from ml.cascade.data import SCENE_LABELS

    OUT.mkdir(parents=True, exist_ok=True)
    rows = train_rows()
    encode_all()

    ids = [row["sample_id"] for row in rows]
    labels = [SCENE_LABELS[row["class"]] for row in rows]
    groups = [DUP.get(row["sample_id"], row["sample_id"]) for row in rows]
    mmap = np.memmap(MEMMAP, dtype=np.float16, mode="r", shape=SHAPE)
    tensor_path = OUT / "train_tensors.npz"
    np.savez(
        tensor_path,
        sample_id=np.array(ids),
        label=np.array(labels, dtype=np.int64),
        group=np.array(groups),
        tensor=np.asarray(mmap),
    )
    del mmap
    manifest = {
        "name": "MARINeX_OOF_TRAIN",
        "split": "TRAIN",
        "n_scenes": N_SCENES,
        "tensor_shape": [N_SCENES, 2, 256, 256],
        "feature_mode": "vh_vv",
        "val_included": False,
        "test_included": False,
        "part_iii_included": False,
        "duplicate_group": DUP,
    }
    if BUNDLE.exists():
        BUNDLE.unlink()
    with zipfile.ZipFile(BUNDLE, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.write(tensor_path, "train_tensors.npz")
        zf.write(RUNNER, "kaggle_oof_train.py")
    record = {
        "bundle": str(BUNDLE),
        "bytes": BUNDLE.stat().st_size,
        "sha256": sha256_file(BUNDLE),
        "n_scenes": N_SCENES,
        "val_included": False,
        "test_included": False,
        "part_iii_included": False,
    }
    (OUT / "PACK.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
