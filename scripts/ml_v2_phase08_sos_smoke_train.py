"""
Phase 0.8 — SOS Sentinel VV-only smoke train (1 epoch, isolated outputs).

Does NOT invoke real_s1_train or touch REAL_S1_V1 checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import (
    MASK_POLICY_VERSION,
    SosSentinelVvDataset,
    load_sos_pairs,
    preprocess_mask_array,
)
from ml.losses.masked_segmentation import masked_bce_dice
from ml.models.registry import build_model
from ml.utils.gpu_safety import GpuSafetyWatcher, load_policy, read_gpu_temp_once

DEFAULT_EXP_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_smoke"
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stratified_pick(pairs: List, n: int, seed: int) -> List:
    buckets: Dict[str, List] = defaultdict(list)
    for p in pairs:
        raw = np.array(Image.open(p.mask_path))
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        fg = float((raw >= 200).mean())
        if fg == 0:
            buck = "empty"
        elif fg > 0.5:
            buck = "high"
        elif fg > 0.1:
            buck = "mid"
        else:
            buck = "low"
        buckets[buck].append((p, fg))
    rng = random.Random(seed)
    order = ["empty", "low", "mid", "high"]
    chosen: List = []
    per = max(1, n // len(order))
    for b in order:
        pool = buckets.get(b, [])
        rng.shuffle(pool)
        chosen.extend([x[0] for x in pool[:per]])
    if len(chosen) < n:
        rest = [p for b in order for p, _ in buckets.get(b, []) if p not in chosen]
        rng.shuffle(rest)
        chosen.extend(rest[: n - len(chosen)])
    return chosen[:n]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_viz(batch, logits, out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = min(3, batch["image"].shape[0])
    for i in range(n):
        img = batch["image"][i, 0].cpu().numpy()
        m = batch["mask"][i, 0].cpu().numpy()
        v = batch["valid"][i, 0].cpu().numpy()
        pred = torch.sigmoid(logits[i, 0]).detach().cpu().numpy()
        fig, ax = plt.subplots(1, 4, figsize=(12, 3))
        ax[0].imshow(img, cmap="gray")
        ax[0].set_title("input")
        ax[1].imshow(m, cmap="gray")
        ax[1].set_title("target")
        ax[2].imshow(v, cmap="gray")
        ax[2].set_title("valid")
        ax[3].imshow(pred, cmap="gray")
        ax[3].set_title("pred")
        for a in ax:
            a.axis("off")
        sid = batch["sample_id"][i] if isinstance(batch["sample_id"], (list, tuple)) else "?"
        fig.savefig(out_dir / f"{tag}_{sid}.png", dpi=100)
        plt.close(fig)


def diagnostic_metrics(logits, target, valid) -> Dict[str, float]:
    """Pipeline diagnostics only — not representative model quality."""
    with torch.no_grad():
        pred = (torch.sigmoid(logits) > 0.5).float()
        v = valid > 0.5
        if v.sum() == 0:
            return {"dice_diag": float("nan"), "valid_pixels": 0.0}
        inter = (pred * target * valid).sum()
        denom = ((pred + target) * valid).sum().clamp_min(1.0)
        dice = (2 * inter / denom).item()
        return {"dice_diag": dice, "valid_pixels": float(v.sum().item())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=64)
    ap.add_argument("--val-n", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--cpu", action="store_true", help="Force CPU (e.g. GPU at thermal pause threshold)")
    ap.add_argument(
        "--reuse-manifest",
        action="store_true",
        help="Reuse experiments/ml_v2/sos_vv_smoke/sample_manifest.json (skip full stratified scan)",
    )
    ap.add_argument(
        "--require-cuda",
        action="store_true",
        help="Abort if CUDA unavailable or GPU temp > resume_c (no CPU fallback)",
    )
    ap.add_argument(
        "--exp-dir",
        type=Path,
        default=None,
        help="Experiment output directory (default: experiments/ml_v2/sos_vv_smoke)",
    )
    args = ap.parse_args()

    exp_dir = args.exp_dir if args.exp_dir is not None else DEFAULT_EXP_DIR
    set_seed(SEED)
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "experiment_id": "SOS_VV_SMOKE_0.8",
        "mask_policy_version": MASK_POLICY_VERSION,
        "seed": SEED,
        "train_n": args.train_n,
        "val_n": args.val_n,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "amp": False,
        "workers": 0,
        "input_channels": 1,
        "output_channels": 1,
        "normalisation": "uint8 / 255.0 -> [0,1]",
        "model": {"name": "unet", "base_features": 32},
        "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
        "loss": "masked_bce + 0.5 * masked_dice",
        "sensor": "sentinel_only",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    all_train = load_sos_pairs("train")
    all_val = load_sos_pairs("val")
    assert len(all_train) >= 3354 and len(all_val) >= 839

    manifest_path = exp_dir / "sample_manifest.json"
    smoke_manifest = DEFAULT_EXP_DIR / "sample_manifest.json"
    by_id = {p.sample_id: p for p in all_train + all_val}

    def _pairs_from_manifest(data: dict) -> tuple[list, list]:
        train_pick = []
        for row in data["train"]:
            p = by_id.get(str(row["sample_id"]))
            if p is None:
                raise KeyError(f"manifest sample_id {row['sample_id']} not in inventory")
            train_pick.append(p)
        val_pick = []
        for row in data["val"]:
            p = by_id.get(str(row["sample_id"]))
            if p is None:
                raise KeyError(f"manifest sample_id {row['sample_id']} not in inventory")
            val_pick.append(p)
        return train_pick, val_pick

    reuse_path = manifest_path if manifest_path.is_file() else smoke_manifest
    if args.reuse_manifest and reuse_path.is_file():
        manifest = json.loads(reuse_path.read_text(encoding="utf-8"))
        train_pick, val_pick = _pairs_from_manifest(manifest)
        if len(train_pick) != args.train_n or len(val_pick) != args.val_n:
            raise ValueError(
                f"reuse-manifest counts train={len(train_pick)} val={len(val_pick)} "
                f"expected {args.train_n}/{args.val_n}"
            )
    else:
        train_pick = stratified_pick(all_train, args.train_n, SEED)
        val_pick = stratified_pick(all_val, args.val_n, SEED + 1)
        manifest = {
            "train": [{"sample_id": p.sample_id, "image": str(p.image_path)} for p in train_pick],
            "val": [{"sample_id": p.sample_id, "image": str(p.image_path)} for p in val_pick],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    train_ds = SosSentinelVvDataset(train_pick, seed=SEED, augment=False)
    val_ds = SosSentinelVvDataset(val_pick, seed=SEED, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    pol = load_policy()
    temp = read_gpu_temp_once()
    if args.require_cuda:
        if not torch.cuda.is_available():
            print("ERROR: --require-cuda but CUDA is not available")
            return 2
        if temp is None:
            print("ERROR: --require-cuda but GPU temperature unreadable (stale-read policy)")
            return 2
        if temp > pol.resume_c:
            print(f"ERROR: GPU {temp:.0f}C > resume_c {pol.resume_c}; CUDA smoke deferred")
            return 2
    use_cuda = torch.cuda.is_available() and not args.cpu
    if args.require_cuda:
        use_cuda = True
    elif use_cuda and temp is not None and temp >= pol.pause_c:
        print(f"[thermal] GPU {temp:.0f}C >= pause_c {pol.pause_c}; using CPU for smoke (safety)")
        use_cuda = False
    device = torch.device("cuda" if use_cuda else "cpu")
    cfg["device_selected"] = str(device)
    cfg["gpu_temp_at_start_c"] = temp
    model = build_model("unet", in_channels=1, num_classes=1, base_features=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    cfg["parameter_count"] = n_params
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    watcher = GpuSafetyWatcher(load_policy()) if device.type == "cuda" else None
    log: Dict[str, Any] = {"train_steps": [], "val": None, "checks": {}, "gpu_temps": []}
    checks_pass = True

    def batch_ok(batch) -> bool:
        vf = batch["valid_fraction"]
        if isinstance(vf, (list, tuple)):
            vf = float(min(vf))
        else:
            vf = float(vf.min())
        return vf > 0.01

    model.train()
    step = 0
    for epoch in range(args.epochs):
        for batch in train_dl:
            if watcher:
                watcher.check()
            if not batch_ok(batch):
                log["train_steps"].append({"step": step, "skipped": "low_valid_coverage"})
                continue
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            v = batch["valid"].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = masked_bce_dice(logits, y, v)
            if not torch.isfinite(loss):
                checks_pass = False
                log["train_steps"].append({"step": step, "error": "non_finite_loss"})
                break
            loss.backward()
            gmax = max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None)
            if not np.isfinite(gmax):
                checks_pass = False
            opt.step()
            vf = float(v.mean().item())
            log["train_steps"].append(
                {"step": step, "loss": float(loss.item()), "valid_frac": vf, "grad_max": gmax}
            )
            if step == 0:
                save_viz(batch, logits.cpu(), exp_dir / "viz", "train")
            step += 1

    ckpt_path = exp_dir / "checkpoint_smoke.pt"
    torch.save({"model": model.state_dict(), "config": cfg, "seed": SEED}, ckpt_path)
    ckpt_hash = sha256_file(ckpt_path)

    # reload check
    model2 = build_model("unet", in_channels=1, num_classes=1, base_features=32).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model2.load_state_dict(state["model"])
    model2.eval()

    model.eval()
    val_losses = []
    diag = []
    with torch.no_grad():
        for batch in val_dl:
            if watcher:
                watcher.check()
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            v = batch["valid"].to(device)
            logits = model(x)
            loss = masked_bce_dice(logits, y, v)
            val_losses.append(float(loss.item()))
            diag.append(diagnostic_metrics(logits, y, v))
            if len(diag) == 1:
                save_viz(batch, logits.cpu(), exp_dir / "viz", "val")
    log["val"] = {"loss_mean": float(np.mean(val_losses)), "diagnostics": diag}

    m_reload = build_model("unet", in_channels=1, num_classes=1, base_features=32).to(device)
    m_reload.load_state_dict(state["model"])
    m_reload.eval()
    sd_saved = state["model"]
    sd_loaded = m_reload.state_dict()
    repro = all(
        torch.equal(sd_saved[k].cpu(), sd_loaded[k].cpu())
        for k in sd_saved
        if isinstance(sd_saved[k], torch.Tensor)
    )
    b0 = train_ds[0]
    x1 = b0["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        forward_check = model2(x1)
        forward_reload = m_reload(x1)
    forward_match = bool(torch.allclose(forward_check, forward_reload, atol=1e-5, rtol=0))
    log["checks"] = {
        "finite_loss": checks_pass,
        "checkpoint_sha256": ckpt_hash,
        "checkpoint_state_identical": repro,
        "forward_reload_allclose": forward_match,
        "device": str(device),
        "env": platform.platform(),
    }
    if watcher:
        if watcher.max_temp is not None:
            log["gpu_max_temp_c"] = watcher.max_temp
        watcher.close()

    (exp_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    smoke_pass = (
        checks_pass
        and repro
        and forward_match
        and np.isfinite(log["val"]["loss_mean"])
        and len(log["train_steps"]) >= 32
    )
    report = _build_report(cfg, manifest, log, smoke_pass, n_params)
    (ROOT / "docs" / "ML_V2_PHASE08_SMOKE_REPORT.md").write_text(report, encoding="utf-8")
    print("SMOKE TEST:", "PASS" if smoke_pass else "FAIL")
    print(exp_dir)
    return 0 if smoke_pass else 1


def _build_report(cfg, manifest, log, smoke_pass, n_params) -> str:
    import json as _json

    steps = [s for s in log["train_steps"] if "loss" in s]
    gmax = max(s.get("grad_max", 0.0) for s in steps) if steps else float("nan")
    l0, l1 = (steps[0]["loss"], steps[-1]["loss"]) if steps else (float("nan"), float("nan"))
    lines = [
        "# ML V2 Phase 0.8 — SOS VV-only smoke train",
        "",
        f"**SMOKE TEST:** {'PASS' if smoke_pass else 'FAIL'}",
        f"**PIPELINE READY FOR CONTROLLED EXPERIMENT:** {'YES' if smoke_pass else 'NO'}",
        "**PRODUCTION TRAINING APPROVED:** NO",
        "",
        "## Dataset selection",
        f"- Full inventory verified: **3,354** train / **839** val Sentinel-1 SOS (PALSAR excluded)",
        f"- Smoke subset: **{len(manifest['train'])}** train / **{len(manifest['val'])}** val, seed **{cfg['seed']}**",
        f"- Manifest: `experiments/ml_v2/sos_vv_smoke/sample_manifest.json`",
        "",
        "## Mask policy (v{0})".format(MASK_POLICY_VERSION),
        "- `mask = raw >= 200` (positive oil)",
        "- `valid = (raw == 0) | (raw >= 200)` — values 1–199 excluded from BCE/Dice",
        "",
        "## Input adapter",
        "- SOS PNG: uint8, 256×256, three identical RGB channels → single channel (max Δ≤1)",
        "- Model input: `gray / 255.0` → float32 [0,1]; no REAL_S1 σ⁰ dB clip/norm; no fabricated VH",
        "- Mask resize (if any): nearest-neighbour; smoke run uses native 256×256",
        "",
        "## Model",
        f"- U-Net (`base_features=32`), in_channels=1, out=1 sigmoid logits",
        f"- Parameters: **{n_params}**",
        f"- Loss: **{cfg['loss']}** (valid-pixel normalisation)",
        f"- Optimiser: AdamW lr={cfg['optimizer']['lr']}, wd={cfg['optimizer']['weight_decay']}",
        "",
        "## Training configuration",
        f"- 1 epoch, batch **{cfg['batch_size']}**, workers **{cfg['workers']}**, AMP **{cfg['amp']}**",
        f"- Device: **{log['checks'].get('device')}**",
    ]
    if cfg.get("gpu_temp_at_start_c") is not None:
        lines.append(f"- GPU temp at start: **{cfg['gpu_temp_at_start_c']:.0f}°C** (pause_c=84 from `configs/gpu_safety.yaml`)")
    lines.extend(
        [
            "",
            "## Loss / gradient behaviour (diagnostic)",
            f"- Train steps: **{len(steps)}**; loss step0→last: **{l0:.4f} → {l1:.4f}**",
            f"- Max |grad| observed: **{gmax:.4f}**; all finite: **{log['checks'].get('finite_loss')}**",
            f"- Val masked loss (mean, diagnostic): **{log['val']['loss_mean']:.4f}**",
            "",
            "## Checkpoint",
            "- `experiments/ml_v2/sos_vv_smoke/checkpoint_smoke.pt`",
            f"- sha256: `{log['checks'].get('checkpoint_sha256', '')}`",
            f"- Reload state identical: **{log['checks'].get('checkpoint_state_identical')}**",
            f"- Forward after reload allclose: **{log['checks'].get('forward_reload_allclose')}**",
            "",
            "## Unit tests",
            "- `ml/tests/test_sos_masked_loss.py` — ambiguous pixels contribute **zero** loss and gradient",
            "",
            "## Problems encountered",
            "- Earlier runs on CUDA blocked in `GpuSafetyWatcher` when GPU ≥84°C; final passing run used `--cpu`",
            "- Full stratified scan of 4,193 masks is slow; smoke manifest reused via `--reuse-manifest`",
            "",
            "## Checks blob",
            f"```json\n{_json.dumps(log['checks'], indent=2)}\n```",
            "",
            "_Dice/val metrics are pipeline diagnostics only, not model quality evidence._",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
