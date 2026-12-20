#!/usr/bin/env python3
"""Optimizer-step smoke + VRAM probe for screening architectures (no full VAL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.losses.segmentation_losses import BCEDiceLoss
from ml.training.research.trainer_integration import (
    build_model_for_experiment_config,
    load_research_yaml,
    merge_research_yaml_into_cfg,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-config", required=True)
    ap.add_argument("--tile", type=int, default=256)
    args = ap.parse_args()
    yaml_doc = load_research_yaml(ROOT / args.research_config)
    cfg = merge_research_yaml_into_cfg({"tile": args.tile, "pos_weight": 10.0}, yaml_doc)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model_for_experiment_config(cfg).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = BCEDiceLoss(pos_weight=10.0).to(device)
    x = torch.randn(2, int(cfg["model"]["in_channels"]), args.tile, args.tile, device=device)
    y = (torch.rand(2, args.tile, args.tile, device=device) > 0.98).float()
    opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logits = model(x)
    if logits.shape[-2:] != y.shape[-2:]:
        raise SystemExit("shape mismatch logits %s mask %s" % (tuple(logits.shape), tuple(y.shape)))
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()
    peak_alloc = peak_reserved = None
    if device == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated() / 1048576.0
        peak_reserved = torch.cuda.max_memory_reserved() / 1048576.0
    out = {
        "config": args.research_config,
        "architecture": yaml_doc.get("screening_architecture_id"),
        "model_name": cfg["model"]["name"],
        "params": nparams,
        "device": device,
        "peak_allocated_mb": peak_alloc,
        "peak_reserved_mb": peak_reserved,
        "optimizer_step": "ok",
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())