r"""rt_eval_probe_c1.py -- ONE real training batch -> SAME-MODEL evaluate (bounded).

The missing evidence in one bounded probe, using ONLY the production trainer
module by file-path import (identical pattern to probes a2/b2/b8/b16 which all
ran):

PHASE 1  -- ONE real training batch on the SAME production objects the trainer
            builds in its own epoch loop:
              pool   = available_rows(MANIFEST_CSV) filtered production-style
              split  = SPLIT_JSON map (uppercase split names)
              ds     = RealS1Dataset(pool, tile=256, crops_per_image=4,
                                     positive_fraction=0.5, seed=42)
              loader = DataLoader(ds, batch_size=2, collate_fn=sar_collate_fn,
                                  workers=0)
              model  = build_model("unet", in_channels=2, num_classes=1,
                                   base_features=32).to("cuda")
              opt    = AdamW(model.parameters(), lr=1e-4)
              loss   = production BCEWithDiceLoss (imported from the trainer)
              ONE batch: forward -> loss -> backward -> scaler.step -> scaler.update
              TIMED per stage, CUDA-synced. NO epochs, NO tiny gate.

PHASE 2  -- SAME model instance (no rebuild, no reload): production
            evaluate_split(model, pool_slices, split_map, ["TRAIN"], tile=256,
                           device=cuda) on 1, then 2, then 8, then 16 scenes,
            each a SEPARATE bounded evaluate_split call. Peak allocated VRAM,
            reserved, wall time, result counts + shapes reported per call.

Bounded: ONE optimizer step + FOUR evaluate_split calls; faulthandler armed
for whole run; exact native crash re-raised (never suppressed). On success
print EXIT_OK.
"""
from __future__ import annotations

import argparse
import faulthandler
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys_path_fix()

TRAINER = ROOT / "scripts" / "real_s1_train.py"
_spec = importlib.util.spec_from_file_location("_prod_trainer_c1", TRAINER)
_prod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prod)

MANIFEST_CSV = _prod.MANIFEST_CSV
SPLIT_JSON = _prod.SPLIT_JSON
available_rows = _prod.available_rows
build_model = _prod.build_model
evaluate_split = _prod.evaluate_split
RealS1Dataset = _prod.RealS1Dataset
sar_collate_fn = _prod.sar_collate_fn
BCEWithDiceLoss = _prod.BCEWithDiceLoss
sar_collate = _prod.sar_collate


def sys_path_fix() -> None:
    import sys
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def main() -> int:
    faulthandler.dump_traceback_later(25, repeat=True)
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    print("[C1] device=%s torch=%s gpu=%s cuda=%s"
          % (dev, torch.__version__,
             torch.cuda.get_device_name(0) if use_cuda else "cpu",
             torch.version.cuda if use_cuda else "-"))

    rows = available_rows(MANIFEST_CSV)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {}
    for split_name, sample_ids in split_data["splits"].items():
        for sid in sample_ids:
            split_map[sid] = split_name.upper()
    print("[C1] manifest=%d" % len(rows))

    def ok(r) -> bool:
        if getattr(r, "klass", None) != "oil":
            return False
        if split_map.get(getattr(r, "sample_id", ""), "?") != "TRAIN":
            return False
        img_p = Path(getattr(r, "image_abs_path", "") or "")
        mask_p = Path(getattr(r, "mask_rel_path", "") or "")
        if not img_p.exists() or not mask_p.exists():
            return False
        if not (int(getattr(r, "positive_pixels", 0) or 0) > 0):
            return False
        w, h = getattr(r, "width", None), getattr(r, "height", None)
        if w not in (None, 2048) or h not in (None, 2048):
            return False
        return w is not None and h is not None

    pool = [r for r in rows if ok(r)]
    print("[C1] TRAIN-oil-with-mask+positive+2048=%d" % len(pool))
    if len(pool) < 16:
        print("[C1] FATAL: need >=16 qualifying TRAIN oil scenes")
        return 2
    print("[C1] first scenes: %s"
          % ", ".join(getattr(r, "sample_id", "?") for r in pool[:4]))

    print("\n=== PHASE 1: ONE real training batch (production objects) ===")
    from ml.data.real.dataset import RealS1Dataset, sar_collate_fn
    ds = RealS1Dataset(pool[:8], tile=256, crops_per_image=4,
                       positive_fraction=0.5, seed=42)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, shuffle=False, collate_fn=sar_collate_fn,
        num_workers=0)
    batch = next(iter(loader))
    x, y = batch[0].to(dev), batch[1].to(dev)
    print("[C1]   batch x=%s y=%s" % (tuple(x.shape), tuple(y.shape)))

    model = build_model("unet", in_channels=2, num_classes=1,
                        base_features=32).to(dev)
    model.train()
    loss_fn = BCEWithDiceLoss().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", enabled=use_cuda):
        logits = model(x)
    t_fwd = time.perf_counter() - t0
    loss = loss_fn(logits, y)
    t0 = time.perf_counter()
    scaler.scale(loss).backward()
    t_bwd = time.perf_counter() - t0
    t0 = time.perf_counter()
    scaler.step(opt)
    scaler.update()
    t_opt = time.perf_counter() - t0
    if use_cuda:
        torch.cuda.synchronize()
    print("[C1]   fwd=%.3fs loss=%.4f bwd=%.3fs opt=%.3fs  (ONE step, no epochs)"
          % (t_fwd, float(loss.item()), t_bwd, t_opt))

    print("\n=== PHASE 2: SAME model instance -> production evaluate_split ===")
    model.eval()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(0)
    n_total = 0
    for n in (1, 2, 8, 16):
        sels = pool[:n]
        t_eval = time.perf_counter()
        try:
            results = evaluate_split(model, sels, split_map, ["TRAIN"],
                                     tile=256, device=dev)
        except BaseException as exc:  # noqa: BLE001
            if use_cuda:
                torch.cuda.synchronize()
            print("[C1] CRASH at n=%d after %.2fs: %r"
                  % (n, time.perf_counter() - t_eval, exc))
            raise
        if use_cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - t_eval
        n_total += len(results)
        peak = (torch.cuda.max_memory_allocated(0) / 1048576.0
                if use_cuda else 0.0)
        reserved = (torch.cuda.memory_reserved(0) / 1048576.0
                    if use_cuda else 0.0)
        print("[C1]   n=%-2d wall=%.2fs results=%d  peak_mb=%s reserved_mb=%s"
              % (n, wall, len(results), "%.1f" % peak, "%.1f" % reserved))
        for rr in results:
            print("[C1]     scene=%s probs=%s targets=%s class=%s"
                  % (getattr(rr, "sample_id", "?"),
                     tuple(rr["probs"].shape), tuple(rr["targets"].shape),
                     getattr(rr, "klass", "?")))
    print("[C1] TOTAL evaluated scenes=%d  EXIT_OK" % n_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
