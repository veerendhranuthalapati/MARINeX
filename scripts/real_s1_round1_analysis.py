"""
Read-only measurement pass that backs the REAL_S1 Round-1 experiment plan.

Never writes into experiments/ (runs are immutable); outputs go to
reports/real_s1_round1/ (gitignored) and bulky per-scene probabilities to
$MARINEX_DATA_ROOT/processed/analysis/<experiment>/.

    python scripts/real_s1_round1_analysis.py crops   # sampler stats + loss decomposition
    python scripts/real_s1_round1_analysis.py val     # full 386-scene VAL protocol metrics
    python scripts/real_s1_round1_analysis.py probe   # VRAM / throughput / thermal per batch

GPU safety: limits are inherited from configs/gpu_safety.yaml through
ml/utils/gpu_safety.py (pause / resume / emergency stop; flags may only tighten
them). Only VAL and TRAIN are read; TEST and LOCKED_TEST are never touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real import storage  # noqa: E402
from ml.evaluation.metrics import (confusion_counts, object_match_counts,  # noqa: E402
                                   reliability_bins)
from ml.utils.gpu_safety import GpuSafetyWatcher, load_policy  # noqa: E402


def _load_trainer():
    spec = importlib.util.spec_from_file_location("real_s1_train", ROOT / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rst = _load_trainer()
OUT = ROOT / "reports" / "real_s1_round1"
EPS = 1e-6  # exactly the trainer's BCEWithDiceLoss constant


# --------------------------------------------------------------------------- #
# GPU watcher (nvidia-smi -lms) with pause / abort
# --------------------------------------------------------------------------- #
class GpuWatch(GpuSafetyWatcher):
    """Shared safety watcher (configs/gpu_safety.yaml); CLI may only tighten."""

    def __init__(self, pause_c=None, resume_c=None, abort_c=None, period_ms=None):
        super().__init__(load_policy(pause_c=pause_c, resume_c=resume_c, emergency_stop_c=abort_c))
        self.pause_c, self.resume_c = self.policy.pause_c, self.policy.resume_c
        self.abort_c = self.policy.emergency_stop_c


def _rows_and_split():
    rows = rst.available_rows(rst.MANIFEST_CSV)
    split_data = json.loads(rst.SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {sid: name.upper() for name, ids in split_data["splits"].items() for sid in ids}
    return rows, split_map


def _load_model(ckpt_path: Path, device: str):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)  # own file
    model = rst.build_model("unet", in_channels=2, num_classes=1, base_features=32)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device), int(ck["epoch"])


# --------------------------------------------------------------------------- #
# 1+3: training-crop statistics and exact loss decomposition
# --------------------------------------------------------------------------- #
class TracedDataset(rst.RealS1Dataset):
    """Byte-for-byte copy of RealS1Dataset.__getitem__ (same RNG calls in the
    same order) that also records how each crop was drawn."""

    def __getitem__(self, index):
        item = self.items[index % len(self.items)]
        t0 = time.perf_counter()
        img, mask = self._get_pair(item)
        load_s = time.perf_counter() - t0
        self._ensure_positive_origins(item, mask)
        h, w = img.shape[:2]
        y, x, drawn = 0, 0, "full"
        if h > self.tile or w > self.tile:
            if (self.positive_fraction > 0.0 and item["pos_origins"]
                    and self.rng.rand() < self.positive_fraction):
                y, x = item["pos_origins"][int(self.rng.randint(len(item["pos_origins"])))]
                drawn = "positive_window"
            else:
                y = int(self.rng.randint(0, max(1, h - self.tile + 1)))
                x = int(self.rng.randint(0, max(1, w - self.tile + 1)))
                drawn = "uniform"
        tile_img = img[y:y + self.tile, x:x + self.tile]
        tile_mask = mask[y:y + self.tile, x:x + self.tile]
        pre_aug_pos = int(np.count_nonzero(tile_mask))
        if self.augment:
            tile_img, tile_mask = self._augment(tile_img, tile_mask)
        img_t, mask_t, meta = self._to_tensors(tile_img, tile_mask, item)
        meta = dict(meta, drawn=drawn, pre_aug_pos=pre_aug_pos, load_s=load_s,
                    n_pos_windows=len(item["pos_origins"]))
        return img_t, mask_t, meta


def _collate(batch):
    return (torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch]),
            [b[2] for b in batch])


def cmd_crops(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, split_map = _rows_and_split()
    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    exp_dir = rst.EXPERIMENTS_DIR / args.experiment
    cfg = json.loads(json.dumps(__import__("yaml").safe_load((exp_dir / "config.yaml").read_text())))
    pos_weight = float(cfg["pos_weight"])
    ds = TracedDataset(train_rows, ["TRAIN"], split_map=split_map, augment=True,
                       crops_per_image=int(cfg["crops_per_image"]),
                       positive_fraction=float(cfg["positive_fraction"]), seed=int(cfg["seed"]))
    g = torch.Generator()
    g.manual_seed(int(cfg["seed"]))
    bs = int(cfg["batch_size"])
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0,
                                         generator=g, collate_fn=_collate)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for name in args.checkpoints:
        m, ep = _load_model(exp_dir / "checkpoints" / ("checkpoint_%s.pt" % name), dev)
        m.train()  # the reported train_loss was computed with train-mode BatchNorm
        models[name] = (m, ep)
    pw = torch.tensor([pos_weight], device=dev)
    watch = GpuWatch(args.pause_c, args.resume_c, args.abort_c) if dev == "cuda" else None
    recs = []
    n_pix = int(cfg["tile"]) ** 2
    t_start = time.time()
    limit = args.max_crops or len(ds)
    for bi, (img, mask, meta) in enumerate(loader):
        if bi * bs >= limit:
            break
        if watch:
            watch.check()
        img, mask = img.to(dev), mask.to(dev)
        per = [dict(m_, mask_pos=int(mask[i].sum().item())) for i, m_ in enumerate(meta)]
        for name, (model, ep) in models.items():
            with torch.no_grad():
                logits = model(img)
            z = logits.detach().float().requires_grad_(True)
            p = torch.sigmoid(z)
            pd = p.detach()
            bce_w_px = F.binary_cross_entropy_with_logits(z, mask, pos_weight=pw, reduction="none")
            bce_u_px = F.binary_cross_entropy_with_logits(z, mask, reduction="none")
            bce_w_s = bce_w_px.mean(dim=(1, 2, 3))
            num = 2.0 * (p * mask).sum(dim=(1, 2, 3)) + EPS
            den = (p + mask).sum(dim=(1, 2, 3)) + EPS
            dice_s = 1.0 - num / den
            # exact trainer loss for this batch = bce_w_px.mean() + dice_s.mean()
            g_bce = torch.autograd.grad(bce_w_px.mean(), z, retain_graph=True)[0]
            g_dice = torch.autograd.grad(dice_s.mean(), z)[0]
            for i in range(img.size(0)):
                per[i].update({
                    name + "_S": float(pd[i].sum()), name + "_I": float((pd[i] * mask[i]).sum()),
                    name + "_bce_w": float(bce_w_s[i].detach()), name + "_bce_u": float(bce_u_px[i].detach().mean()),
                    name + "_dice": float(dice_s[i].detach()),
                    name + "_gnorm_bce": float(g_bce[i].norm()), name + "_gnorm_dice": float(g_dice[i].norm()),
                    name + "_fp05": int(((pd[i] >= 0.5) & (mask[i] == 0)).sum()),
                })
        for i, r in enumerate(per):
            r["batch"] = bi
            r["klass"] = r.pop("klass")
            r.pop("tile_hw", None)
            r.pop("split", None)
            recs.append(r)
        if bi % 200 == 0:
            el = time.time() - t_start
            print("[crops] batch %d/%d  %.0fs  temp=%s" % (bi, math.ceil(limit / bs), el,
                                                            watch.temp if watch else "-"), flush=True)
    if watch:
        watch.close()
    keys = list(recs[0].keys())
    import csv
    path = OUT / ("crops_%s.csv" % args.experiment)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(recs)
    print("wrote %s rows=%d  n_pix_per_crop=%d  pos_weight=%.4f  elapsed=%.0fs  pauses=%s"
          % (path, len(recs), n_pix, pos_weight, time.time() - t_start,
             watch.pauses if watch else 0), flush=True)


# --------------------------------------------------------------------------- #
# 5+7: full VAL protocol (all 386 scenes) with the best checkpoint
# --------------------------------------------------------------------------- #
THRESHOLDS = [0.02, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.97, 0.99]
OBJ_THRESHOLDS = [0.3, 0.5, 0.65, 0.8, 0.9]
OBJ_MIN_AREAS = [1, 100]


def cmd_val(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, split_map = _rows_and_split()
    val_rows = sorted([r for r in rows if split_map.get(r.sample_id) == "VAL"], key=lambda r: r.sample_id)
    exp_dir = rst.EXPERIMENTS_DIR / args.experiment
    metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    sub_ids = set(metrics["config"]["val_sample_ids"])
    recomputed = {r.sample_id for r in rst._pick_val_subset(val_rows, len(sub_ids))}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ep = _load_model(exp_dir / "checkpoints" / "checkpoint_best.pt", dev)
    model.eval()
    prob_dir = Path(storage.data_root()) / "processed" / "analysis" / args.experiment / "val_probs_u8"
    prob_dir.mkdir(parents=True, exist_ok=True)
    watch = GpuWatch(args.pause_c, args.resume_c, args.abort_c) if dev == "cuda" else None
    scenes = []
    calib = {}
    t0 = time.time()
    todo = val_rows[: args.max_scenes] if args.max_scenes else val_rows
    for k, r in enumerate(todo):
        res = rst.evaluate_split(model, [r], split_map, ["VAL"], tile=256, device=dev,
                                 chunk_size=4, sync_every=2, cooldown_s=0.0,
                                 throttle=watch.check if watch else None)
        if not res:
            scenes.append({"sample_id": r.sample_id, "klass": r.klass, "error": "load_failed"})
            continue
        probs, gt = res[0]["probs"], (res[0]["targets"] > 0)
        np.savez_compressed(prob_dir / (r.sample_id + ".npz"),
                            p=np.round(probs * 255).astype(np.uint8))
        rec = {"sample_id": r.sample_id, "klass": r.klass, "in_subset48": r.sample_id in sub_ids,
               "gt_pixels": int(gt.sum()), "n_pixels": int(gt.size),
               "max_prob": float(probs.max()), "mean_prob": float(probs.mean()),
               "p999": float(np.quantile(probs, 0.999)),
               "counts": {}, "objects": {}}
        for th in THRESHOLDS:
            rec["counts"][str(th)] = confusion_counts(gt, probs >= th)
        for th in OBJ_THRESHOLDS:
            for ma in OBJ_MIN_AREAS:
                rec["objects"]["%s@%d" % (th, ma)] = object_match_counts(gt, probs >= th, min_area=ma)
        b = reliability_bins(gt, probs, n_bins=20)
        acc = calib.setdefault(r.klass, {kk: np.zeros(20) for kk in b})
        for kk in b:
            acc[kk] += b[kk]
        scenes.append(rec)
        if k % 10 == 0:
            print("[val] %d/%d %s %.0fs temp=%s" % (k + 1, len(todo), r.sample_id, time.time() - t0,
                                                    watch.temp if watch else "-"), flush=True)
    if watch:
        watch.close()
    out = {"experiment": args.experiment, "checkpoint_epoch": ep, "thresholds": THRESHOLDS,
           "subset48_matches_recorded": recomputed == sub_ids, "n_scenes": len(scenes),
           "elapsed_s": round(time.time() - t0, 1),
           "thermal": {"pauses": watch.pauses if watch else 0,
                       "paused_s": round(watch.paused_s, 1) if watch else 0,
                       "max_temp": watch.max_temp if watch else None},
           "calibration": {k: {kk: v.tolist() for kk, v in b.items()} for k, b in calib.items()},
           "scenes": scenes}
    path = OUT / ("val_full_%s.json" % args.experiment)
    path.write_text(json.dumps(out), encoding="utf-8")
    print("wrote", path, "elapsed", out["elapsed_s"], "thermal", out["thermal"], flush=True)


# --------------------------------------------------------------------------- #
# 6: VRAM / throughput / power / temperature per batch size
# --------------------------------------------------------------------------- #
def cmd_probe(args):
    OUT.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "probe needs CUDA"
    dev = "cuda"
    watch = GpuWatch(args.pause_c, args.resume_c, args.abort_c, period_ms=500)
    results = []
    try:
        for paced in (False, True):
            for bs in args.batches:
                # cool down before every configuration so runs start comparably
                t_c = time.time()
                while watch.temp is not None and watch.temp > args.start_c and time.time() - t_c < 300:
                    time.sleep(1.0)
                torch.manual_seed(0)
                model = rst.build_model("unet", in_channels=2, num_classes=1, base_features=32).to(dev)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                loss_fn = rst.BCEWithDiceLoss(pos_weight=69.91).to(dev)
                x = torch.randn(bs, 2, 256, 256, device=dev)
                y = (torch.rand(bs, 1, 256, 256, device=dev) < 0.04).float()
                for _ in range(3):  # warm-up (cudnn autotune, allocator)
                    opt.zero_grad(set_to_none=True)
                    loss_fn(model(x), y).backward()
                    opt.step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                temp0 = watch.temp
                steps, t_gpu, t_begin = 0, 0.0, time.time()
                while time.time() - t_begin < args.seconds:
                    watch.check()
                    s0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    loss_fn(model(x), y).backward()
                    opt.step()
                    torch.cuda.synchronize()
                    t_gpu += time.perf_counter() - s0
                    steps += 1
                    if paced:
                        time.sleep(args.cooldown_ms / 1000.0)
                t_end = time.time()
                win = watch.window(t_begin, t_end)
                rec = {
                    "batch": bs, "paced_ms": args.cooldown_ms if paced else 0,
                    "seconds": round(t_end - t_begin, 1), "steps": steps,
                    "samples_per_s": round(steps * bs / (t_end - t_begin), 2),
                    "gpu_ms_per_step": round(1000 * t_gpu / max(steps, 1), 2),
                    "gpu_ms_per_sample": round(1000 * t_gpu / max(steps * bs, 1), 3),
                    "torch_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "torch_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    "smi_peak_mem_mb": max((s[4] for s in win), default=None),
                    "temp_start_c": temp0, "temp_end_c": watch.temp,
                    "temp_max_c": max((s[1] for s in win), default=None),
                    "power_avg_w": round(float(np.mean([s[2] for s in win])), 2) if win else None,
                    "util_avg_pct": round(float(np.mean([s[3] for s in win])), 1) if win else None,
                    "thermal_pauses_total": watch.pauses,
                }
                rec["joules_per_sample"] = (round(rec["power_avg_w"] / rec["samples_per_s"], 3)
                                            if rec["power_avg_w"] and rec["samples_per_s"] else None)
                results.append(rec)
                print("[probe]", json.dumps(rec), flush=True)
                del model, opt, x, y
                torch.cuda.empty_cache()
    finally:
        watch.close()
        path = OUT / "probe_batch_thermal.json"
        path.write_text(json.dumps({"results": results, "pause_c": watch.pause_c,
                                    "resume_c": watch.resume_c, "abort_c": watch.abort_c,
                                    "gpu_samples": [list(s) for s in watch.samples]}), encoding="utf-8")
        print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crops", "val", "probe"])
    ap.add_argument("--experiment", default="full_20261105_slow_seed42")
    ap.add_argument("--checkpoints", nargs="+", default=["best", "last"])
    ap.add_argument("--max-crops", type=int, default=0)
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--cooldown-ms", type=int, default=100)
    ap.add_argument("--start-c", type=float, default=65.0)
    # None = inherit configs/gpu_safety.yaml; explicit values may only be stricter
    ap.add_argument("--pause-c", type=float, default=None)
    ap.add_argument("--resume-c", type=float, default=None)
    ap.add_argument("--abort-c", type=float, default=None)
    args = ap.parse_args()
    {"crops": cmd_crops, "val": cmd_val, "probe": cmd_probe}[args.cmd](args)


if __name__ == "__main__":
    main()
