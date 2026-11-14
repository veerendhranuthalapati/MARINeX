"""
Phase 0.18 — Recall experiment launcher (configs B/D). CPU smoke only unless --train on cool GPU.

Initialises from frozen V3 checkpoint (not SOS). Does not overwrite cantarell_sos_finetune_v0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

from ml.evaluation.external.cantarell2020 import default_dataset_root
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path as v3_ckpt_path


def _phase16_module():
    path = ROOT / "scripts" / "ml_v3_phase16_cantarell_finetune.py"
    spec = importlib.util.spec_from_file_location("ml_v3_phase16_cantarell_finetune", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load phase16 trainer")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

V3_INIT = v3_ckpt_path(ROOT)

EXPERIMENTS = {
    "B": {
        "experiment_id": "CANTARELL_V3_TVERSKY_V1",
        "exp_dir": ROOT / "experiments" / "ml_v3" / "cantarell_recall_tversky_v1",
        "config_yaml": "configs/training/phase017_exp_B_tversky_PROPOSAL.yaml",
        "loss_mode": "bce_tversky",
        "sampler_fg_boost": 3.0,
        "sampler_small_slick_extra": 1.0,
    },
    "D": {
        "experiment_id": "CANTARELL_V3_SMALL_SLICK_SAMPLER_V1",
        "exp_dir": ROOT / "experiments" / "ml_v3" / "cantarell_small_slick_sampler_v1",
        "config_yaml": "configs/training/phase017_exp_D_small_slick_sampler_PROPOSAL.yaml",
        "loss_mode": "bce_dice",
        "sampler_fg_boost": 5.0,
        "sampler_small_slick_extra": 2.0,
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=["B", "D"], required=True)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--train", action="store_true", help="Full GPU training — use only on cool/cloud GPU")
    ap.add_argument("--dataset-root", type=Path, default=None)
    args = ap.parse_args()

    spec = EXPERIMENTS[args.experiment]
    root = args.dataset_root or default_dataset_root()
    spec["exp_dir"].mkdir(parents=True, exist_ok=True)
    meta = {
        "phase": "0.18",
        "experiment": args.experiment,
        "spec": {k: str(v) if isinstance(v, Path) else v for k, v in spec.items()},
        "init_checkpoint": str(V3_INIT),
        "init_sha256": V3_SHA,
        "status": "PROPOSED_NOT_EXECUTED",
    }
    (spec["exp_dir"] / "experiment_launcher.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    p16 = _phase16_module()
    pf = p16.preflight(root)
    pf["v3_init_verified"] = V3_INIT.is_file()
    (spec["exp_dir"] / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
    print(json.dumps({"experiment": args.experiment, "pf_ok": pf["dataset_audit"]["ok"]}, indent=2))

    if args.preflight_only:
        return 0 if pf["dataset_audit"]["ok"] else 1

    if not args.cpu_smoke and not args.train:
        print("Use --cpu-smoke or --train (GPU, cool host only)")
        return 0

    device = torch.device("cuda" if args.train and torch.cuda.is_available() else "cpu")
    if args.train and device.type != "cuda":
        print("CUDA required for --train")
        return 2

    result = p16.run_training(
        root,
        device,
        resume=False,
        max_epochs=1 if args.cpu_smoke else 20,
        max_steps=2 if args.cpu_smoke else None,
        augment=not args.cpu_smoke,
        watcher=None,
        exp_dir=spec["exp_dir"],
        init_ckpt=V3_INIT,
        init_sha=V3_SHA,
        loss_mode=spec["loss_mode"],
        experiment_id=spec["experiment_id"],
        sampler_fg_boost=spec["sampler_fg_boost"],
        sampler_small_slick_extra=spec["sampler_small_slick_extra"],
    )
    meta["status"] = result.get("status")
    meta["cpu_smoke"] = bool(args.cpu_smoke)
    (spec["exp_dir"] / "experiment_launcher.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"status": result.get("status"), "best_val_dice": result.get("best_val_micro_dice")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
