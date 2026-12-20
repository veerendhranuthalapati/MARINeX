"""
Representative B0 VRAM probe (scratch; not an official experiment).

Uses frozen B0 yaml + REAL_S1_V2 TRAIN loader, real augment/crops, AdamW step.
"""
from __future__ import annotations

import json
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports/real_s1/research_v2/B0_WORKLOAD_PROBE.json"


def main() -> int:
    import yaml

    from ml.data.real.dataset import RealS1Dataset, available_rows
    from ml.models.unet import UNetBaseline
    from ml.training.thermal_guard import merge_thermal_guard_config, thermal_preflight
    from ml.training.research.trainer_integration import (
        load_research_yaml,
        resolve_research_dataset_paths,
    )
    from scripts.real_s1_train import BCEWithDiceLoss, make_safety_watcher

    B0 = ROOT / "configs/training/research/b0_real_s1_unet_frozen.yaml"
    doc = load_research_yaml(B0)
    tcfg = doc["training"]
    manifest, split, _ver, inv, _ = resolve_research_dataset_paths(B0, ROOT)

    if not torch.cuda.is_available():
        print("CUDA required for workload probe", flush=True)
        return 2

    tg = merge_thermal_guard_config(doc.get("thermal_guard"))
    pf = thermal_preflight(tg)
    if pf.get("conflict"):
        print("thermal preflight conflict", pf["conflict_reason"], flush=True)
        return 3

    split_data = json.loads(split.read_text(encoding="utf-8"))
    split_map = {}
    for sn, ids in split_data["splits"].items():
        for sid in ids:
            split_map[sid] = sn.upper()
    rows = available_rows(manifest, split_json=split, strict=True)
    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    val_rows = [r for r in rows if split_map.get(r.sample_id) == "VAL"]

    args = Namespace(
        tile=tcfg["tile"],
        batch_size=tcfg["batch_size"],
        accum=tcfg["grad_accumulation"],
        crops=tcfg["crops_per_image"],
        positive_fraction=tcfg["positive_fraction"],
        workers=0,
        brightness_db=0.0,
        hard_negative_fraction=tcfg["hard_negative_fraction"],
        dice_mode=tcfg["dice_mode"],
        pos_weight=-1.0,
        max_pos_weight=0.0,
        thermal_pause_c=None,
        thermal_resume_c=None,
        thermal_emergency_c=None,
        _thermal_guard_yaml=doc.get("thermal_guard"),
        telemetry=True,
    )

    from scripts import real_s1_train as rst

    dev = {"device": "cuda"}
    pos_weight = rst._compute_pos_weight(train_rows)
    loss_fn = BCEWithDiceLoss(pos_weight=pos_weight, dice_mode=tcfg["dice_mode"])
    if getattr(loss_fn, "bce", None) is not None and loss_fn.bce.pos_weight is not None:
        loss_fn.bce.pos_weight = loss_fn.bce.pos_weight.to(dev["device"])
    per_step, accum = int(tcfg["batch_size"]), int(tcfg["grad_accumulation"])

    ds = RealS1Dataset(
        train_rows,
        ["TRAIN"],
        split_map=split_map,
        augment=tcfg["augment_train"],
        crops_per_image=tcfg["crops_per_image"],
        positive_fraction=float(tcfg["positive_fraction"]),
        seed=42,
        hard_negative_fraction=float(tcfg["hard_negative_fraction"]),
        brightness_db=0.0,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=per_step, shuffle=True, num_workers=0
    )

    model = UNetBaseline(
        in_channels=2, num_classes=1, base_features=doc["model"]["base_features"]
    ).to(dev["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])

    log_dir = ROOT / "reports/real_s1/research_v2/_probe_thermal_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    guard = make_safety_watcher(args, None, print, "cuda", log_dir=log_dir)
    temps = []

    torch.cuda.reset_peak_memory_stats()
    oom = False
    batches = 0
    try:
        for img, mask, _meta in loader:
            guard.check()
            temps.append(guard.temp)
            img = img.to(dev["device"])
            mask = mask.to(dev["device"])
            opt.zero_grad(set_to_none=True)
            logits = model(img)
            loss = loss_fn(logits, mask) / accum
            loss.backward()
            opt.step()
            guard.check()
            batches += 1
            if batches >= 8:
                break
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            oom = True
        else:
            raise
    finally:
        if guard:
            guard.close()

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scratch": True,
        "not_official_experiment": True,
        "b0_config": str(B0),
        "manifest": str(manifest),
        "split": str(split),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "batches_ran": batches,
        "batch_size": per_step,
        "crops_per_image": tcfg["crops_per_image"],
        "tile": tcfg["tile"],
        "amp": False,
        "pos_weight": pos_weight,
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1048576, 1),
        "oom": oom,
        "thermal_backend": getattr(guard, "backend", ""),
        "thermal_preflight": pf,
        "temp_samples_c": [t for t in temps if t is not None],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 1 if oom else 0


if __name__ == "__main__":
    raise SystemExit(main())