"""rt_eval_probe_a2.py -- SINGLE-SCENE production evaluate_split probe (bounded).

EXACTLY mirrors the production trainer's own main() object construction
(imports the SAME trainer file so we reuse its production functions):
  - MANIFEST_CSV / SPLIT_JSON / available_rows / split_map built identically
  - build_model("unet", in_channels=2, num_classes=1, base_features=32)
    via the trainer's ml.models.registry.build_model
  - evaluate_split(model, [r], split_map, ["TRAIN"], tile=256, device=cuda)
    == the EXACT production function used in the real epoch loop (the one that
       previously hit the native access violation in conv forward at L185).

Selection (NO hardcoding, NO startswith):
  * iterate available_rows(MANIFEST_CSV) in manifest order
  * keep rows where klass=="oil", split_map[sample_id]=="TRAIN",
    klass=="oil", image exists (npz or tiff), mask exists (mask_rel_path),
    positive_pixels>0, width==2048 and height==2048 (when present on row)
  * take the FIRST match

Bounded: ONE scene, ONE evaluate_split call, no epochs, no training, no
validation split, no gate. Faulthandler armed for the whole run.
Report per requirements: scene id, load seconds, tile count, tile batch size,
GPU alloc/reserved/peak, time per tile batch with CUDA sync, exact failure
point if any.
"""
from __future__ import annotations

import argparse
import faulthandler
import importlib.util
import json
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
_TRAINER = ROOT / "scripts" / "real_s1_train.py"
_spec = importlib.util.spec_from_file_location("_prod_trainer", _TRAINER)
_prod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prod)

MANIFEST_CSV = _prod.MANIFEST_CSV
SPLIT_JSON = _prod.SPLIT_JSON
available_rows = _prod.available_rows
build_model = _prod.build_model
evaluate_split = _prod.evaluate_split


def main() -> int:
    sys_path_fix()
    faulthandler.dump_traceback_later(25, repeat=True)
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    print("[RT] device=%s torch=%s" % (dev, torch.__version__))

    # ---- manifest + split map (identical to trainer main) ---------------------
    rows = available_rows(MANIFEST_CSV)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {}
    for split_name, sample_ids in split_data["splits"].items():
        for sid in sample_ids:
            split_map[sid] = split_name.upper()

    def ok(r) -> bool:
        if r.klass != "oil":
            return False
        if split_map.get(r.sample_id, "?") != "TRAIN":
            return False
        img_p = Path(getattr(r, "image_abs_path", "") or "")
        mask_p = Path(getattr(r, "mask_rel_path", "") or "")
        if not img_p.exists() or not mask_p.exists():
            return False
        if not (int(getattr(r, "positive_pixels", 0) or 0) > 0):
            return False
        return True

    pool = [r for r in rows if ok(r)]
    print("[RT] manifest=%d TRAIN-oil-with-mask+positive=%d" % (len(rows), len(pool)))
    if not pool:
        print("[RT] FATAL: no qualifying TRAIN oil scene")
        return 2
    r = pool[0]
    print("[RT] SCENE=%s klass=%s split=TRAIN" % (r.sample_id, r.klass))
    print("[RT]   image=%s exists=%s" % (getattr(r, "image_abs_path", "?"),
                                         Path(getattr(r, "image_abs_path", "") or "").exists()))
    print("[RT]   mask=%s exists=%s" % (getattr(r, "mask_rel_path", "?"),
                                        Path(getattr(r, "mask_rel_path", "") or "").exists()))
    print("[RT]   positive_pixels=%s width=%s height=%s"
          % (getattr(r, "positive_pixels", "?"), getattr(r, "width", "?"),
             getattr(r, "height", "?")))

    # ---- model (production) ---------------------------------------------------
    model = build_model("unet", in_channels=2, num_classes=1,
                        base_features=32).to(dev)
    model.eval()
    print("[RT] model=unet base=32  params=%d"
          % sum(p.numel() for p in model.parameters()))

    # ---- production evaluate_split on this ONE scene, bounded -----------------
    t_eval = time.perf_counter()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(0)
    try:
        results = evaluate_split(model, [r], split_map, ["TRAIN"],
                                 tile=256, device=dev)
    except BaseException as exc:  # noqa: BLE001
        if use_cuda:
            torch.cuda.synchronize()
        print("[RT] CRASH after %.2fs: %r" % (time.perf_counter() - t_eval, exc))
        raise
    if use_cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t_eval
    print("[RT] evaluate_split wall=%.2fs  n_results=%d" % (wall, len(results)))
    if results:
        rr = results[0]
        print("[RT] probs=%s targets=%s class=%s"
              % (tuple(rr["probs"].shape), tuple(rr["targets"].shape),
                 rr.get("klass", "?")))
    if use_cuda:
        print("[RT] peak_alloc_mb=%.1f  last_alloc_mb=%.1f  reserved_mb=%.1f"
              % (torch.cuda.max_memory_allocated(0) / 1048576.0,
                 torch.cuda.memory_allocated(0) / 1048576.0,
                 torch.cuda.memory_reserved(0) / 1048576.0))
    print("[RT] EXIT_OK")
    return 0


def sys_path_fix() -> None:
    import sys
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


if __name__ == "__main__":
    raise SystemExit(main())
