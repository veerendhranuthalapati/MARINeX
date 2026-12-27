"""Pack TRAIN caches and frozen cascade weights for the soft-gate region trainer.

VAL is not copied here; the existing VAL pack is attached separately.
TEST and Part III are never read. TRAIN caches are split into shards because
the full TRAIN cache is larger than local free disk.

Pass ``--meta-only`` to rebuild ``MARINeX_REGION_META.bin`` (embedding
``expected_shards.json`` with shard and VAL checksums) and update ``PACK.json``
without rewriting the multi-GB TRAIN shards.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("MARINEX_DATA_ROOT") or Path.home() / "marinex_data")
CACHE = DATA / "processed" / "sentinel1" / "cache"
INDEX = DATA / "processed" / "sentinel1" / "cache_index.csv"
OUT = DATA / "kaggle_staging" / "region_soft_gate_2026-12-27"
VAL_OUT = DATA / "kaggle_staging" / "s1_soft_gate_val_2026-12-27"
FORBIDDEN = ("test", "locked", "partiii", "13761290")
S1 = ROOT / "experiments/real_s1/copilot_S1_scene_median_seed42/checkpoints/checkpoint_best.pt"
REF = ROOT / "experiments/real_s1/copilot_S1_scene_median_seed42/scene_norm_ref.json"
CLF = ROOT / "experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/checkpoint_best.pt"
RUNNER = ROOT / "scripts/kaggle_region_soft_gate.py"
SHARD_LIMIT = 3500 * 1024**2
PROTOCOL = "region_soft_gate_2026-12-27_v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse(text: str) -> None:
    if any(tok in text.lower() for tok in FORBIDDEN):
        raise RuntimeError(f"refusing forbidden path or id {text}")


def train_rows() -> list[dict]:
    rows = []
    with INDEX.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["dataset_split"] != "TRAIN":
                continue
            refuse(row["sample_id"])
            path = CACHE / f"{row['sample_id']}.npz"
            if not path.is_file():
                raise RuntimeError(f"missing TRAIN cache {row['sample_id']}")
            rows.append(row)
    rows.sort(key=lambda r: r["sample_id"])
    if len(rows) != 1798:
        raise RuntimeError(f"TRAIN expected 1798, got {len(rows)}")
    return rows


def write_shard(path: Path, rows: list[dict]) -> None:
    if path.exists():
        path.unlink()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for row in rows:
            zf.write(CACHE / f"{row['sample_id']}.npz", f"cache/{row['sample_id']}.npz")


def _load_val_pack_record() -> dict:
    val_pack_path = VAL_OUT / "PACK.json"
    if not val_pack_path.is_file():
        raise FileNotFoundError(f"missing {val_pack_path}")
    data = json.loads(val_pack_path.read_text(encoding="utf-8"))
    return {
        "file": Path(data["bundle"]).name,
        "bytes": int(data["bytes"]),
        "sha256": data["sha256"],
        "n_scenes": int(data["n_scenes"]),
    }


def _build_meta(rows: list[dict], shard_records: list[dict], val_record: dict) -> dict:
    refs = json.loads(REF.read_text(encoding="utf-8"))
    index_path = OUT / "train_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "class", "positive_pixels"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "sample_id": row["sample_id"],
                "class": row["class"],
                "positive_pixels": row["positive_pixels"],
            })
    manifest = {
        "name": "MARINeX_REGION_SOFT_GATE",
        "protocol": PROTOCOL,
        "split_fit": "TRAIN",
        "n_train": 1798,
        "n_shards": len(shard_records),
        "val_included_in_train_shards": False,
        "test_included": False,
        "part_iii_included": False,
        "pixel_cut": 0.50,
        "gate": "soft",
        "region_feature_input": "scene_median_shifted_clipped",
        "nested_mined_oof": True,
        "ref_ch0": refs["ref_ch0"],
        "ref_ch1": refs["ref_ch1"],
        "s1_sha256": sha256_file(S1),
        "classifier_sha256": sha256_file(CLF),
        "scene_norm_sha256": sha256_file(REF),
        "runner_sha256": sha256_file(RUNNER),
        "val_pack": val_record["file"],
    }
    expected_shards = {
        "protocol": PROTOCOL,
        "n_train": 1798,
        "n_shards": len(shard_records),
        "train_shards": shard_records,
        "val_pack": val_record,
    }
    meta = OUT / "MARINeX_REGION_META.bin"
    tmp = meta.with_suffix(".bin.tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
            zf.writestr("expected_shards.json", json.dumps(expected_shards, indent=2))
            zf.write(index_path, "train_index.csv")
            zf.write(S1, "weights/s1_checkpoint_best.pt")
            zf.write(REF, "weights/scene_norm_ref.json")
            zf.write(CLF, "weights/classifier_checkpoint_best.pt")
            zf.write(RUNNER, "kaggle_region_soft_gate.py")
        with zipfile.ZipFile(tmp) as zf:
            if zf.testzip() is not None:
                raise RuntimeError("meta zip CRC verification failed")
        tmp.replace(meta)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return {
        "file": meta.name,
        "bytes": meta.stat().st_size,
        "sha256": sha256_file(meta),
        "runner_sha256": manifest["runner_sha256"],
    }


def _existing_shard_records(rows: list[dict]) -> list[dict]:
    pack_path = OUT / "PACK.json"
    if not pack_path.is_file():
        raise FileNotFoundError(f"missing {pack_path}; run full pack first")
    existing = json.loads(pack_path.read_text(encoding="utf-8"))
    want = {row["sample_id"] for row in rows}
    seen = set()
    records = []
    for entry in existing["train_shards"]:
        p = OUT / entry["file"]
        if not p.is_file() or p.stat().st_size != int(entry["bytes"]):
            raise RuntimeError(f"existing shard missing or size mismatch: {entry['file']}")
        with zipfile.ZipFile(p) as zf:
            ids = [Path(n).name[: -len(".npz")] for n in zf.namelist() if n.startswith("cache/") and n.endswith(".npz")]
            for sample_id in ids:
                refuse(sample_id)
                if sample_id in seen:
                    raise RuntimeError(f"duplicate id across shards: {sample_id}")
                seen.add(sample_id)
        records.append({
            "file": entry["file"],
            "bytes": int(entry["bytes"]),
            "sha256": entry["sha256"],
            "n_scenes": len(ids),
        })
    if seen != want:
        raise RuntimeError(f"existing shards do not match 1798 TRAIN ids (missing={len(want - seen)}, extra={len(seen - want)})")
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-only", action="store_true", help="Rebuild only MARINeX_REGION_META.bin using existing verified shards.")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = train_rows()
    val_record = _load_val_pack_record()

    if args.meta_only:
        if shutil.disk_usage(DATA).free < 512 * 1024**2:
            raise RuntimeError("need at least 512 MiB free to rebuild meta pack")
        shard_records = _existing_shard_records(rows)
        meta_record = _build_meta(rows, shard_records, val_record)
        record = {
            "protocol": PROTOCOL,
            "meta": {k: meta_record[k] for k in ("file", "bytes", "sha256")},
            "runner_sha256": meta_record["runner_sha256"],
            "train_shards": shard_records,
            "val_pack": val_record,
            "n_train": 1798,
            "n_shards": len(shard_records),
            "val_pack_required": val_record["file"],
            "test_included": False,
            "part_iii_included": False,
        }
        (OUT / "PACK.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2), flush=True)
        return 0

    if shutil.disk_usage(DATA).free < 5 * 1024**3:
        raise RuntimeError("need at least 5 GB free to write the next TRAIN shard")

    shards = []
    packed = set()
    for path in sorted(OUT.glob("MARINeX_REGION_TRAIN_*.bin")):
        with zipfile.ZipFile(path) as zf:
            ids = [Path(n).name[: -len(".npz")] for n in zf.namelist() if n.startswith("cache/")]
        if not ids:
            raise RuntimeError(f"empty shard {path.name}")
        for sample_id in ids:
            refuse(sample_id)
        packed.update(ids)
        shards.append(path)
        print(f"keeping {path.name} scenes={len(ids)}", flush=True)

    current = []
    current_bytes = 0
    shard_id = len(shards) + 1
    for row in rows:
        if row["sample_id"] in packed:
            continue
        size = (CACHE / f"{row['sample_id']}.npz").stat().st_size
        if current and current_bytes + size > SHARD_LIMIT:
            path = OUT / f"MARINeX_REGION_TRAIN_{shard_id:02d}.bin"
            print(f"writing {path.name} scenes={len(current)}", flush=True)
            write_shard(path, current)
            shards.append(path)
            shard_id += 1
            current = []
            current_bytes = 0
            if shutil.disk_usage(DATA).free < 5 * 1024**3:
                raise RuntimeError("disk fell below 5 GB while packing")
        current.append(row)
        current_bytes += size
    if current:
        path = OUT / f"MARINeX_REGION_TRAIN_{shard_id:02d}.bin"
        print(f"writing {path.name} scenes={len(current)}", flush=True)
        write_shard(path, current)
        shards.append(path)

    shard_records = []
    packed_now = set()
    for path in shards:
        with zipfile.ZipFile(path) as zf:
            ids = [Path(n).name[: -len(".npz")] for n in zf.namelist() if n.startswith("cache/")]
        packed_now.update(ids)
        shard_records.append({
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "n_scenes": len(ids),
        })
    if packed_now != {row["sample_id"] for row in rows}:
        raise RuntimeError("TRAIN shards do not cover all 1798 TRAIN scenes")

    meta_record = _build_meta(rows, shard_records, val_record)
    record = {
        "protocol": PROTOCOL,
        "meta": {k: meta_record[k] for k in ("file", "bytes", "sha256")},
        "runner_sha256": meta_record["runner_sha256"],
        "train_shards": shard_records,
        "val_pack": val_record,
        "n_train": 1798,
        "n_shards": len(shards),
        "val_pack_required": val_record["file"],
        "test_included": False,
        "part_iii_included": False,
    }
    (OUT / "PACK.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
