"""Reproduce full-VAL global Dice/IoU at report threshold via training VAL stack."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real.dataset import available_rows
from ml.evaluation import real_s1_val
from ml.models.registry import build_model
from ml.training.retrain_v2_split import assert_split_rows, filter_train_val
from scripts.real_s1_train import _load_pair, full_val_evaluate, make_safety_watcher

MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT = ROOT / "data/splits/real_s1_v1_split.json"
EXPERIMENTS = ROOT / "experiments/real_s1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", default="")
    args = ap.parse_args()
    exp_dir = EXPERIMENTS / args.experiment
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    from ml.data.real.dataset import stable_tile_meta
    split_map = stable_tile_meta([], SPLIT)
    rows = filter_train_val(available_rows(MANIFEST), split_map)
    assert_split_rows(rows, split_map, "audit_reference_reproduce")
    val_rows = [r for r in rows if split_map[r.sample_id] == "VAL"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf = int(cfg.get("model", {}).get("base_features", 32))
    model = build_model("unet", in_channels=2, num_classes=1, base_features=bf)
    ck = torch.load(exp_dir / "checkpoints" / "checkpoint_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    partial = Path(args.partial) if args.partial else None
    pacing = {"chunk_size": 4, "sync_every": 2, "cooldown_s": 0.5 if device == "cuda" else 0.0}
    table, _, elapsed = full_val_evaluate(
        model, val_rows, split_map, tile=int(cfg["tile"]), device=device,
        eval_pacing=pacing, dice_mode="per_sample", partial_path=partial, log=print,
        expected_scenes=386,
    )
    rep_thr = float(json.loads((exp_dir / "metrics.json").read_text())["best"]["report_threshold"])
    summ = real_s1_val.summarize(table, n_boot=100, seed=42)
    g = summ["at_report_threshold"]["global"]
    payload = {
        "experiment": args.experiment,
        "report_threshold": rep_thr,
        "global_dice": float(g["dice"]),
        "global_iou": float(g["iou"]),
        "oil_dice": float(summ["at_report_threshold"]["oil_scenes"]["dice"]),
        "elapsed_s": elapsed,
        "n_scenes": int(summ["n_scenes"]),
        "protocol": real_s1_val.PROTOCOL_VERSION,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()