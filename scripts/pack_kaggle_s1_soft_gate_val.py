"""Pack VAL-only S1 + soft-gate forensic inputs for private Kaggle upload.

TEST and Part III are never copied. Output goes under marinex_data/kaggle_staging.
"""
from __future__ import annotations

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
OUT = DATA / "kaggle_staging" / "s1_soft_gate_val_2026-12-27"
BUNDLE = OUT / "MARINeX_S1_soft_gate_VAL.bin"
FORBIDDEN = ("test", "locked", "partiii", "13761290")
S1 = ROOT / "experiments/real_s1/copilot_S1_scene_median_seed42/checkpoints/checkpoint_best.pt"
REF = ROOT / "experiments/real_s1/copilot_S1_scene_median_seed42/scene_norm_ref.json"
CLF = ROOT / "experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/checkpoint_best.pt"
RUNNER = ROOT / "scripts/kaggle_s1_soft_gate_val.py"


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


def main() -> int:
    if shutil.disk_usage(DATA).free < 8 * 1024**3:
        raise RuntimeError("need at least 8 GB free to pack the VAL dataset")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with INDEX.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["dataset_split"] != "VAL":
                continue
            refuse(row["sample_id"])
            path = CACHE / f"{row['sample_id']}.npz"
            if not path.is_file():
                raise RuntimeError(f"missing VAL cache {row['sample_id']}")
            rows.append(row)
    rows.sort(key=lambda r: r["sample_id"])
    if len(rows) != 386:
        raise RuntimeError(f"VAL expected 386, got {len(rows)}")
    refs = json.loads(REF.read_text(encoding="utf-8"))
    manifest = {
        "name": "MARINeX_S1_soft_gate_VAL",
        "split": "VAL",
        "n_scenes": 386,
        "classes": {
            "oil": sum(r["class"] == "oil" for r in rows),
            "lookalike": sum(r["class"] == "lookalike" for r in rows),
            "no_oil": sum(r["class"] == "no_oil" for r in rows),
        },
        "test_included": False,
        "part_iii_included": False,
        "ref_ch0": refs["ref_ch0"],
        "ref_ch1": refs["ref_ch1"],
        "s1_sha256": sha256_file(S1),
        "classifier_sha256": sha256_file(CLF),
        "scene_norm_sha256": sha256_file(REF),
    }
    index_path = OUT / "val_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "class", "positive_pixels"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "class": row["class"],
                    "positive_pixels": row["positive_pixels"],
                }
            )
    if BUNDLE.exists():
        BUNDLE.unlink()
    with zipfile.ZipFile(BUNDLE, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.write(index_path, "val_index.csv")
        zf.write(S1, "weights/s1_checkpoint_best.pt")
        zf.write(REF, "weights/scene_norm_ref.json")
        zf.write(CLF, "weights/classifier_checkpoint_best.pt")
        zf.write(RUNNER, "kaggle_s1_soft_gate_val.py")
        for i, row in enumerate(rows, start=1):
            zf.write(CACHE / f"{row['sample_id']}.npz", f"cache/{row['sample_id']}.npz")
            if i % 50 == 0 or i == 386:
                print(f"packed {i}/386", flush=True)
    record = {
        "bundle": str(BUNDLE),
        "bytes": BUNDLE.stat().st_size,
        "sha256": sha256_file(BUNDLE),
        "n_scenes": 386,
        "test_included": False,
        "part_iii_included": False,
    }
    (OUT / "PACK.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
