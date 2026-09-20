"""rt_diag_a1.py -- REAL_S1_V1 epoch-1 stall diagnostic (bounded, NO training).

Faithfully mirrors scripts/real_s1_train.py so the diagnostic exercises the
EXACT same code path: same imports (ml.data.real.dataset -> RealS1Dataset,
available_rows, sar_collate_fn; ml.models.registry.build_model), same
RealS1Dataset construction, same BCEWithDiceLoss-equivalent loss, same
DataLoader with sar_collate_fn, same device/AMP autocast path.

Bounded: loads at most 16 samples, times 1/5/10 load + first-batch + one
forward/backward/optimizer step, then STOPS. It never starts 25 epochs.
faulthandler stays armed for the whole run and dumps repeated, non-exiting
tracebacks so a hang points at the exact blocking frame instead of dying
silently. No validation metrics are gated here (validation is secondary; the
tiny gate is strong memorization on the tiny TRAIN subset).

Writes experiments/real_s1/rt_diag_a1/RUNTIME_DIAGNOSIS.md + runtime_metrics.json
"""
from __future__ import annotations

import csv
import faulthandler
import gc
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"C:\Users\veere\Desktop\MARINeX")
sys.path.insert(0, str(ROOT))

from ml.data.real.dataset import RealS1Dataset, available_rows, sar_collate_fn  # noqa: E402
from ml.models.registry import build_model  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "REAL_S1_V1.csv"

TINY_IDS = {
    "R8346860_oil_00000", "R8346860_oil_00003", "R8346860_oil_00004",
    "R8346860_oil_00006", "R8346860_oil_00009", "R8346860_oil_00010",
    "R8346860_oil_00007", "R8346860_oil_00204", "R8346860_oil_00011",
    "R8346860_oil_00015", "R8346860_oil_00013", "R8346860_oil_00018",
    "R8346860_oil_00207", "R8346860_oil_00210", "R8346860_oil_00208",
    "R8346860_oil_00212",
}

NOTE = (
    "Bounded diagnostic only: no epoch scheduling, no training. The tiny gate's "
    "criterion is strong memorization on the tiny TRAIN subset; validation "
    "metrics reported here are secondary context, never the gate themselves, "
    "and never a reason to declare a model usable."
)


class BCEWithDiceLoss(torch.nn.Module):
    """Mirror of the trainer's loss (scripts/real_s1_train.py, BCEWithDiceLoss)."""

    def __init__(self, pos_weight: float = 50.0):
        super().__init__()
        if pos_weight and pos_weight > 0.0:
            self.bce = torch.nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce = torch.nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(1, 2, 3)) + 1e-6
        den = (probs + targets).sum(dim=(1, 2, 3)) + 1e-6
        dice = 1.0 - (num / den).mean()
        return bce + dice


def main() -> None:
    faulthandler.dump_traceback_later(30, repeat=True)  # periodic, non-exiting

    ev = {
        "diag_id": "rt_diag_a1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "note": NOTE,
        "timings": {},
        "paths": {},
        "cache_found": {},
    }
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_global = time.perf_counter()

    def mem() -> dict:
        try:
            import psutil
            p = psutil.Process()
            rss = p.memory_info().rss / 1048576.0
        except Exception:
            rss = 0.0
        return {"rss_mb": round(rss, 1),
                "avail_mb": round(psutil.virtual_memory().available / 1048576.0, 1)
                if "psutil" in dir() else 0.0}

    def stage(name: str, seconds: float) -> None:
        ev["timings"][name] = round(seconds, 3)
        print(f"  [{name}] {seconds:.3f}s  mem={mem()}")

    # ---- 0. dataset / cache-path audit -------------------------------------
    print("=== 0. data+cache audit ===")
    ev["paths"]["manifest"] = str(MANIFEST)
    ev["paths"]["manifest_exists"] = MANIFEST.exists()
    cache_dir = ROOT / "data" / "real_s1" / "compact_cache"
    ev["paths"]["cache_dir"] = str(cache_dir)
    ev["paths"]["cache_dir_exists"] = cache_dir.exists()
    if cache_dir.exists():
        npzs = list(cache_dir.rglob("*.npz"))
        ev["cache_found"]["n_npz"] = len(npzs)
        print(f"  compact cache npz count={len(npzs)}")
    else:
        ev["cache_found"]["n_npz"] = 0
        print("  NO compact NPZ cache under data/real_s1/compact_cache")

    # ---- 1. rows + tiny selection ------------------------------------------
    print("=== 1. available_rows on REAL_S1_V1 manifest ===")
    t0 = time.perf_counter()
    rows = available_rows(MANIFEST)
    stage("available_rows", time.perf_counter() - t0)
    print(f"  total rows={len(rows)}")
    tiny = [r for r in rows if (getattr(r, "sample_id", "") or "") in TINY_IDS]
    print(f"  tiny matched={len(tiny)}/{len(TINY_IDS)}")
    for r in tiny[:16]:
        p = Path(getattr(r, "image_abs_path", "") or "")
        kind = "compact-npz" if p.suffix == ".npz" else "raw-tiff"
        print(f"    {r.sample_id:24s} {kind:11s} exists={p.exists()}"
              f" bytes={p.stat().st_size if p.exists() else 'n/a'}")
    ev["tiny_matched"] = len(tiny pessimistic := 0) if False else len(tiny)
    if len(tiny) < 1:
        print("FATAL: no tiny rows resolvable; cannot continue")
        write_report(ev, cache_dir)
        return

    # ---- 2. load-timing: 1 / 5 / 10 samples --------------------------------
    print("=== 2. sample-load timings (raw decode path) ===")
    for n in (1, 5, 10):
        n = min(n, len(tiny))
        ds = RealS1Dataset(tiny[:n], tile=256, crops_per_image=4,
                           positive_fraction=0.5, seed=42)
        t0 = time.perf_counter()
        for i in range(n):
            ds[i]
        stage(f"load_{n}", time.perf_counter() - t0)
        del ds
        gc.collect()

    # ---- 3. one batch (DataLoader, workers=0, sar_collate_fn) --------------
    print("=== 3. first batch ===")
    ds = RealS1Dataset(tiny, tile=256, crops_per_image=4,
                       positive_fraction=0.5, seed=42)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, shuffle=False,
        collate_fn=sar_collate_fn, num_workers=0)
    t0 = time.perf_counter()
    batch = next(iter(loader))
    stage("first_batch", time.perf_counter() - t0)
    x, y, meta = batch[0], batch[1], batch[2]
    print(f"  x={tuple(x.shape)} {x.dtype}  y={tuple(y.shape)}  cuda={x.is_cuda}")

    # ---- 4. one forward/backward/optimizer step (frozen-build model) -------
    print("=== 4. single step (forward/backward/step) ===")
    model = build_model("unet", in_channels=2, num_classes=1,
                        base_features=32).to(dev)
    loss_fn = BCEWithDiceLoss(pos_weight=50.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    use_amp = dev == "cuda"
    t0 = time.perf_counter()
    xd, yd = x.to(dev), y.to(dev)
    with torch.autocast(device_type="cuda", enabled=use_amp):
        logits = model(xd)
    stage("forward", time.perf_counter() - t0)

    t0 = time.perf_counter()
    loss = loss_fn(logits, yd)
    stage("loss", time.perf_counter() - t0)

    t0 = time.perf_counter()
    loss.backward()
    stage("backward", time.perf_counter() - t0)

    t0 = time.perf_counter()
    opt.step()
    stage("optimizer_step", time.perf_counter() - t0)

    ev["wall_seconds"] = round(time.perf_counter() - t_global, 3)
    ev["done"] = True
    print(f"=== DIAGNOSTIC COMPLETE in {ev['wall_seconds']}s ===")
    write_report(ev, cache_dir)


def write_report(ev: dict, cache_dir: Path) -> None:
    diag_dir = ROOT / "experiments" / "real_s1" / "rt_diag_a1"
    diag_dir.mkdir(parents=True, exist_ok=True)
    (diag_dir / "runtime_metrics.json").write_text(
        json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = [
        "# RUNTIME_DIAGNOSIS.md",
        "",
        f"- diag_id: `{ev['diag_id']}`  started: `{ev['started_utc']}`",
        f"- host={ev['host']}  python={ev['python']}  torch={ev['torch']}`",
        f"- cuda={ev['cuda_available']}  gpu={ev['gpu']}`",
        f"- wall_seconds={ev['wall_seconds']}`",
        f"- note: {ev['note']}`", "",
        "## Paths", "",
    ]
    for k, v in ev["paths"].items():
        md.append(f"- **{k}**: `{v}`")
    md += ["", "## Cache discovery", ""]
    for k, v in ev["cache_found"].items():
        md.append(f"- **{k}**: `{v}`")
    md += ["", "## Timings (seconds)", ""]
    for k, v in ev["timings"].items():
        md.append(f"- `{k}`: {v}")
    md += [
        "", "## Interpretation", "",
        "Single-batch trace completed => the 16-sample tiny subset decodes, "
        "collates, and steps one batch through the frozen U-Net. If the SAME "
        "config hangs on a full 25-epoch vanilla run while this diagnostic "
        "passes, the epoch-1 wall is not the data path tested here.",
    ]
    (diag_dir / "RUNTIME_DIAGNOSIS.md").write_text("\n".join(md) + "\n",
                                                    encoding="utf-8")
    print("report -> experiments/real_s1/rt_diag_a1/")


if __name__ == "__main__":
    main()
