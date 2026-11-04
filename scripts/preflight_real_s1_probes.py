"""
Isolated REAL_S1 preflight probes (subprocess-safe when invoked as __main__).
Writes JSON summary to --out path. Each probe runs in-process; caller should
wrap this script in a subprocess with a wall-clock timeout.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT = ROOT / "data/splits/real_s1_v1_split.json"


def _env_record() -> dict:
    import platform

    rec = {
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "executable": sys.executable,
    }
    try:
        import numpy as np

        rec["numpy"] = np.__version__
    except Exception as e:
        rec["numpy_error"] = str(e)
    try:
        import torch

        rec["torch"] = torch.__version__
        rec["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            rec["cuda_version"] = torch.version.cuda
            rec["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            rec["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as e:
        rec["torch_error"] = str(e)
    for mod_name, key in [
        ("cv2", "opencv"),
        ("rasterio", "rasterio"),
        ("PIL", "pillow"),
    ]:
        try:
            m = __import__(mod_name)
            rec[key] = getattr(m, "__version__", "unknown")
        except Exception:
            rec[key] = None
    return rec


def probe_decode(n: int = 200) -> dict:
    import importlib.util

    from ml.data.real.dataset import available_rows

    trainer = ROOT / "scripts" / "real_s1_train.py"
    spec = importlib.util.spec_from_file_location("_rst_preflight", trainer)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    load_pair = mod._load_pair

    rows = available_rows(MANIFEST)
    if not rows:
        return {"pass": False, "error": "no available rows (manifest/cache empty)"}
    random.seed(42)
    sample = random.sample(rows, min(n, len(rows)))
    t0 = time.time()
    for i, row in enumerate(sample):
        img, mask = load_pair(row)
        if img is None or mask is None:
            return {"pass": False, "error": f"decode failed at index {i}", "sample_id": row.sample_id}
    return {
        "pass": True,
        "n": len(sample),
        "seconds": round(time.time() - t0, 2),
        "num_workers": 0,
    }


def probe_cpu_train(steps: int = 20) -> dict:
    import torch
    from torch import nn
    from ml.models.registry import build_model

    torch.manual_seed(0)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=16)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for step in range(steps):
        x = torch.randn(2, 2, 256, 256)
        y = (torch.rand(2, 1, 256, 256) > 0.9).float()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        if not torch.isfinite(loss):
            return {"pass": False, "error": f"non-finite loss at step {step}", "loss": float(loss)}
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return {"pass": True, "steps": steps, "loss_last": losses[-1], "device": "cpu"}


def probe_gpu_train(steps: int = 50, amp: bool = False, workers: int = 0) -> dict:
    import torch
    from torch import nn
    from ml.models.registry import build_model

    if not torch.cuda.is_available():
        return {"pass": None, "skipped": True, "reason": "cuda not available"}
    from torch.amp import autocast, GradScaler

    torch.manual_seed(0)
    device = torch.device("cuda")
    model = build_model("unet", in_channels=2, num_classes=1, base_features=16).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = GradScaler("cuda") if amp else None
    pin = False
    losses = []
    t0 = time.time()
    for step in range(steps):
        x = torch.randn(2, 2, 256, 256, device=device, pin_memory=pin)
        y = (torch.rand(2, 1, 256, 256, device=device) > 0.9).float()
        opt.zero_grad(set_to_none=True)
        if amp:
            with autocast("cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                return {"pass": False, "error": f"non-finite loss step {step}", "amp": True}
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            logits = model(x)
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                return {"pass": False, "error": f"non-finite loss step {step}", "amp": False}
            loss.backward()
            opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 10 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return {
        "pass": True,
        "steps": steps,
        "amp": amp,
        "workers": workers,
        "pin_memory": pin,
        "seconds": round(time.time() - t0, 2),
        "loss_last": losses[-1],
        "device": "cuda",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="JSON output path")
    ap.add_argument("--decode-n", type=int, default=200)
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()

    out = {"environment": _env_record(), "probes": {}}
    try:
        out["probes"]["decode"] = probe_decode(args.decode_n)
        out["probes"]["cpu_train"] = probe_cpu_train(20)
        if args.skip_gpu:
            out["probes"]["gpu_train_fp32"] = {"pass": None, "skipped": True}
            out["probes"]["gpu_train_amp"] = {"pass": None, "skipped": True}
        else:
            out["probes"]["gpu_train_fp32"] = probe_gpu_train(50, amp=False)
            g = out["probes"]["gpu_train_fp32"]
            if g.get("pass"):
                out["probes"]["gpu_train_amp"] = probe_gpu_train(50, amp=True, workers=2)
            else:
                out["probes"]["gpu_train_amp"] = {
                    "pass": None,
                    "skipped": True,
                    "reason": "gpu fp32 probe failed",
                }
    except Exception as e:
        out["fatal"] = {"error": str(e), "traceback": traceback.format_exc()}
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        return 2

    required_pass = [
        out["probes"]["decode"].get("pass"),
        out["probes"]["cpu_train"].get("pass"),
    ]
    g0 = out["probes"].get("gpu_train_fp32", {})
    if g0.get("skipped"):
        out["gate"] = "cpu_only_cuda_unavailable"
    elif g0.get("pass"):
        g1 = out["probes"].get("gpu_train_amp", {})
        out["gate"] = "pass_all" if g1.get("pass") else "pass_fp32_only"
    else:
        out["gate"] = "fail"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if out["gate"] in ("pass_all", "pass_fp32_only", "cpu_only_cuda_unavailable") else 1


if __name__ == "__main__":
    raise SystemExit(main())
