"""
Validate B0 frozen config and V2 gates. Does not train.

  python scripts/research_b0_preflight.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
B0 = ROOT / "configs/training/research/b0_real_s1_unet_frozen.yaml"
V2_MANIFEST = ROOT / "data/manifests/REAL_S1_V2.csv"
V2_SPLIT = ROOT / "data/splits/real_s1_v2_split.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def b0_cli_argv(seed: int) -> list[str]:
    cfg = yaml.safe_load(B0.read_text(encoding="utf-8"))
    t = cfg["training"]
    return [
        "--experiment",
        cfg["experiment_id_template"].format(seed=seed),
        "--new",
        "--selection",
        t["selection"],
        "--optimizer",
        t["optimizer"],
        "--optimizer-param-groups",
        t["optimizer_param_groups"],
        "--lr",
        str(t["lr"]),
        "--weight-decay",
        str(t["weight_decay"]),
        "--batch-size",
        str(t["batch_size"]),
        "--accum",
        str(t["grad_accumulation"]),
        "--no-amp",
        "--crops",
        str(t["crops_per_image"]),
        "--positive-fraction",
        str(t["positive_fraction"]),
        "--epochs",
        str(t["epochs"]),
        "--patience",
        str(t["patience"]),
        "--workers",
        "0",
        "--tile",
        str(t["tile"]),
        "--base-features",
        str(cfg["model"]["base_features"]),
        "--dice-mode",
        t["dice_mode"],
        "--hard-negative-fraction",
        str(t["hard_negative_fraction"]),
        "--pos-weight",
        "-1",
        "--seed",
        str(seed),
    ]


def main() -> int:
    if not B0.is_file():
        print("MISSING", B0)
        return 2
    cfg = yaml.safe_load(B0.read_text(encoding="utf-8"))
    fails = []
    if not V2_MANIFEST.is_file():
        fails.append("REAL_S1_V2 manifest not frozen: %s" % V2_MANIFEST)
    if not V2_SPLIT.is_file():
        fails.append("REAL_S1_V2 split not frozen: %s" % V2_SPLIT)
    if cfg.get("status") != "frozen_active":
        fails.append("B0 yaml status must be frozen_active (got %s)" % cfg.get("status"))
    out = ROOT / "reports/real_s1/research_v2/B0_PREFLIGHT.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "b0_config_sha256": _sha256(B0),
        "gates_pass": len(fails) == 0,
        "failures": fails,
        "seeds": cfg["training"]["seeds"],
        "example_argv_seed42": b0_cli_argv(42),
    }
    if V2_SPLIT.is_file():
        payload["v2_split_sha256"] = _sha256(V2_SPLIT)
    if V2_MANIFEST.is_file():
        payload["v2_manifest_sha256"] = _sha256(V2_MANIFEST)
    inv = cfg.get("inventory") or {}
    payload["expected_inventory"] = inv
    if V2_SPLIT.is_file() and inv:
        import json

        split = json.loads(V2_SPLIT.read_text(encoding="utf-8"))
        for key, sk in (("train_n", "train"), ("val_n", "val"), ("test_n", "test")):
            actual = split["sample_counts"][sk]["n"]
            exp = inv.get(key)
            if exp is not None and actual != exp:
                fails.append("split %s count %d != b0 inventory %s" % (sk, actual, exp))
    if V2_MANIFEST.is_file() and V2_SPLIT.is_file():
        import os
        import sys

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        os.environ.setdefault("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))
        from ml.data.real.open_set_inventory import resolve_open_set_rows
        from ml.data.real import storage

        cache = storage.data_root() / "processed/sentinel1/cache"
        res = resolve_open_set_rows(V2_MANIFEST, V2_SPLIT, cache)
        from ml.data.real.v2_freeze import split_assign

        assign = split_assign(json.loads(V2_SPLIT.read_text(encoding="utf-8")))
        tr = sum(1 for r in res.rows if assign.get(r.sample_id) == "TRAIN")
        va = sum(1 for r in res.rows if assign.get(r.sample_id) == "VAL")
        payload["open_set_train"] = tr
        payload["open_set_val"] = va
        if inv.get("open_set_train") and tr != inv["open_set_train"]:
            fails.append("open_set TRAIN %d != inventory %d" % (tr, inv["open_set_train"]))
        if inv.get("open_set_val") and va != inv["open_set_val"]:
            fails.append("open_set VAL %d != inventory %d" % (va, inv["open_set_val"]))
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())