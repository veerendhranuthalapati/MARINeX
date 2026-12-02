"""Model-free sampler dry run: print per-epoch hard-negative and positive-window stats."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real import hard_negatives  # noqa: E402
from ml.data.real.dataset import RealS1Dataset  # noqa: E402
from ml.data.real.dataset import available_rows  # noqa: E402

MANIFEST_CSV = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT_JSON = ROOT / "data/splits/real_s1_v1_split.json"


def _load_train(rows, split_map, *, args, hn_origins):
    return RealS1Dataset(
        rows,
        ["TRAIN"],
        split_map=split_map,
        augment=False,
        crops_per_image=args.crops,
        positive_fraction=args.positive_fraction,
        seed=args.seed,
        hard_negative_fraction=args.hard_negative_fraction,
        hard_negative_origins=hn_origins,
        worker_seed_fix=args.worker_seed_fix,
    )


def _epoch_stats(ds, *, progress_every: int = 400) -> dict:
    pos_px = tot_px = 0
    draws = Counter()
    n = len(ds)
    for i in range(n):
        if progress_every > 0 and i > 0 and i % progress_every == 0:
            print("  progress %d/%d" % (i, n), flush=True)
        _img, mask, meta = ds[i]
        tot_px += mask.numel()
        pos_px += int((mask > 0).sum())
        klass = meta["klass"]
        if isinstance(klass, list):
            klass = klass[0]
        draws[(klass, meta.get("draw", "?"))] += 1
    hn = sum(v for (klass, draw), v in draws.items() if draw == "hard_negative")
    la = sum(v for (klass, draw), v in draws.items() if klass == "lookalike")
    oil_pos = sum(v for (klass, draw), v in draws.items()
                  if klass == "oil" and draw == "positive_window")
    oil_crops = sum(v for (klass, _), v in draws.items() if klass == "oil")
    return {
        "crops": len(ds),
        "crops_hard_negative": hn,
        "crops_lookalike": la,
        "positive_fraction": (pos_px / tot_px) if tot_px else 0.0,
        "oil_positive_window_fraction": (oil_pos / oil_crops) if oil_crops else 0.0,
        "draws": {f"{k}/{d}": v for (k, d), v in sorted(draws.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crops", type=int, default=4)
    ap.add_argument("--positive-fraction", type=float, default=0.5)
    ap.add_argument("--hard-negative-fraction", type=float, default=0.5)
    ap.add_argument("--hard-negative-index", default="")
    ap.add_argument("--worker-seed-fix", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if not MANIFEST_CSV.exists():
        raise SystemExit("missing manifest")
    rows = available_rows(MANIFEST_CSV)
    split_map = {}
    for split_name, sids in json.loads(SPLIT_JSON.read_text(encoding="utf-8"))["splits"].items():
        for sid in sids:
            split_map[sid] = split_name.upper()
    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]

    hn_origins = {}
    if args.hard_negative_fraction > 0:
        idx = Path(args.hard_negative_index or os.environ.get("MARINEX_HN_INDEX", ""))
        if not idx.is_file():
            dr = os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))
            idx = Path(dr) / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
        index = hard_negatives.load_index(idx)
        hn_origins = hard_negatives.validate_index(
            index, split_map, {r.sample_id: r.klass for r in rows},
            hard_negatives.sha256_file(SPLIT_JSON),
            {r.sample_id: (int(r.height), int(r.width)) for r in rows if r.height and r.width},
        )
        train_ids = {r.sample_id for r in train_rows}
        hn_origins = {k: v for k, v in hn_origins.items() if k in train_ids}

    import torch
    ds = _load_train(train_rows, split_map, args=args, hn_origins=hn_origins)
    out = []
    out_json = Path(args.out_json) if args.out_json else (
        Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
        / "_retrain_v2/sampling_dry_run.json")
    for epoch in range(1, args.epochs + 1):
        print("epoch %02d start (%d crops)" % (epoch, len(ds)), flush=True)
        ds.set_epoch(epoch)
        st = _epoch_stats(ds)
        st["epoch"] = epoch
        out.append(st)
        print("epoch %02d  crops_hard_negative=%d  positive_fraction=%.6f  oil_pos_win=%.4f"
              % (epoch, st["crops_hard_negative"], st["positive_fraction"],
                 st["oil_positive_window_fraction"]))

    stable_hn = all(700 <= r["crops_hard_negative"] <= 1100 for r in out)
    stable_pf = all(0.02 <= r["positive_fraction"] <= 0.06 for r in out)
    gate = {"stable_hn": stable_hn, "stable_pf": stable_pf, "epochs": out}
    print("stable_hn", stable_hn, "stable_pf", stable_pf, flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(gate, indent=1), encoding="utf-8")
    print("wrote", out_json, flush=True)
    if not (stable_hn and stable_pf):
        raise SystemExit(1)


if __name__ == "__main__":
    main()