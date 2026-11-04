"""rt_eval_probe_b8.py -- CLEAN SIXTEEN-SCENE production evaluate_split probe.

Identical construction to probes a2/b2 and the production trainer's own main():
imports the SAME production trainer file and reuses its production functions:
  - available_rows(MANIFEST_CSV)          -- production manifest reader
  - SPLIT_JSON split map                  -- production split file
  - build_model("unet", in_channels=2, num_classes=1, base_features=32)
  - evaluate_split(model, scenes, split_map, ["TRAIN"], tile=256, device=cuda)
    == the EXACT production function used in the real epoch loop.

Selection (NO hardcoding, NO startswith, manifest order):
  for each manifest row r keep iff r.klass=="oil" and
  split_map[r.sample_id]=="TRAIN" and image_abs_path exists and
  mask_rel_path exists and positive_pixels>0 and width==2048 and
  height==2048 (when present on row). Take the FIRST EIGHT such rows.

Bounded: EIGHT scenes, ONE evaluate_split call, no epochs, no training, no tiny
gate, no validation gate. faulthandler armed for whole run. On success print
all 8 scene ids, peak VRAM, wall time, result shapes, EXIT_OK. On crash: exact
native error, last successful scene/tile batch, peak VRAM, native stack via
faulthandler dump -- do not suppress the crash.
"""
from __future__ import annotations

import argparse
import faulthandler
import importlib.util
import json
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
_TRAINER = ROOT / "scripts" / "real_s1_train.py"
_spec = importlib.util.spec_from_file_location("_prod_trainer_b8", _TRAINER)
_prod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prod)

MANIFEST_CSV = _prod.MANIFEST_CSV
SPLIT_JSON = _prod.SPLIT_JSON
available_rows = _prod.available_rows
build_model = _prod.build_model
evaluate_split = _prod.evaluate_split


def sys_path_fix() -> None:
    import sys
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def main() -> int:
    sys_path_fix()
    faulthandler.dump_traceback_later(40, repeat=True)
    import torch
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    print("[B16] device=%s torch=%s" % (dev, torch.__version__))
    if use_cuda:
        print("[B16] gpu=%s cuda=%s" % (torch.cuda.get_device_name(0),
                                       torch.version.cuda))

    rows = available_rows(MANIFEST_CSV)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {}
    for split_name, sample_ids in split_data["splits"].items():
        for sid in sample_ids:
            split_map[sid] = split_name.upper()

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
        if w is None or h is None or int(w) != 2048 or int(h) != 2048:
            return False
        return True

    pool = [r for r in rows if ok(r)]
    print("[B16] manifest=%d TRAIN-oil-mask+positive+2048=%d" % (len(rows), len(pool)))
    if len(pool) < 8:
        print("[B16] FATAL: need >=16 qualifying TRAIN oil scenes (have %d)" % len(pool))
        return 2
    sels = pool[:16]
    for r in sels:
        print("[B16]   SCENE=%s klass=%s split=TRAIN pos=%s W=%s H=%s"
              % (getattr(r, "sample_id", "?"), getattr(r, "klass", "?"),
                 getattr(r, "positive_pixels", "?"), getattr(r, "width", "?"),
                 getattr(r, "height", "?")))

    model = build_model("unet", in_channels=2, num_classes=1,
                        base_features=32).to(dev)
    model.eval()
    print("[B16] model=unet base=32  params=%d"
          % sum(p.numel() for p in model.parameters()))

    t_eval = time.perf_counter()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(0)
    try:
        results = evaluate_split(model, sels, split_map, ["TRAIN"],
                                 tile=256, device=dev)
    except BaseException as exc:  # noqa: BLE001
        if use_cuda:
            torch.cuda.synchronize()
        print("[B16] CRASH after %.2fs: %r" % (time.perf_counter() - t_eval, exc))
        raise
    if use_cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t_eval
    print("[B16] evaluate_split wall=%.2fs  n_results=%d" % (wall, len(results)))
    for rr in results:
        print("[B16]   scene=%s probs=%s targets=%s class=%s"
              % (rr.get("sample_id", "?"), tuple(rr["probs"].shape),
                 tuple(rr["targets"].shape), rr.get("klass", "?")))
    if use_cuda:
        print("[B16] peak_alloc_mb=%.1f  last_alloc_mb=%.1f  reserved_mb=%.1f"
              % (torch.cuda.max_memory_allocated(0) / 1048576.0,
                 torch.cuda.memory_allocated(0) / 1048576.0,
                 torch.cuda.memory_reserved(0) / 1048576.0))
    print("[B16] EXIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
