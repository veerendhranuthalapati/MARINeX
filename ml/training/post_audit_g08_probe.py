"""G08 bounded production TRAIN diagnostic (CPU)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.amp import GradScaler, autocast

from ml.training.post_audit_train_resume import training_microbatch_oom


def _unclipped_grad_norm(model: torch.nn.Module) -> float:
    gn_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            gn_sq += float(p.grad.data.norm(2).item() ** 2)
    return gn_sq ** 0.5


def run_bounded_cpu_probe(
    repo: Path,
    data_root: Path,
    *,
    seed: int = 42,
    max_updates: int = 40,
    max_active_s: float = 15 * 60,
) -> Dict[str, Any]:
    from scripts.real_s1_train import (
        BCEWithDiceLoss,
        SPLIT_JSON,
        MANIFEST_CSV,
        _pick_tiny_scenes,
        available_rows,
        build_model,
        device_info,
        seed_all,
    )
    from ml.data.real.dataset import RealS1Dataset
    import json

    manifest = repo / MANIFEST_CSV
    split_path = repo / SPLIT_JSON
    if not manifest.is_file() or not split_path.is_file():
        return {"ok": False, "reason": "manifest_or_split_missing", "smoke_only": True}
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split_map = {sid: part.upper() for part, ids in split["splits"].items() for sid in ids}
    rows = available_rows(manifest)
    if not rows:
        return {"ok": False, "reason": "no_downloaded_rows", "smoke_only": True}
    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    train_rows = _pick_tiny_scenes(sorted(train_rows, key=lambda x: x.sample_id), 4)
    sample_ids = [r.sample_id for r in train_rows]

    seed_all(seed)
    dev = device_info("cpu")
    model = build_model("unet", in_channels=2, num_classes=1, base_features=32).to(dev["device"])
    model.train()
    loss_fn = BCEWithDiceLoss(pos_weight=0.0, dice_mode="per_sample").to(dev["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scaler = GradScaler("cuda", enabled=False)
    ds = RealS1Dataset(
        train_rows,
        ["TRAIN"],
        split_map=split_map,
        augment=True,
        crops_per_image=4,
        positive_fraction=0.5,
        seed=seed,
        hard_negative_fraction=0.0,
        hard_negative_origins={},
        brightness_db=0.0,
        worker_seed_fix=True,
        sampling_tables=None,
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)
    ds.set_epoch(1)

    t0 = time.time()
    losses: List[float] = []
    grad_norms: List[float] = []
    crop_keys: List[str] = []
    updates = 0
    while updates < max_updates and (time.time() - t0) < max_active_s:
        for img, mask, meta in loader:
            if updates >= max_updates or (time.time() - t0) >= max_active_s:
                break
            img = img.to(dev["device"])
            mask = mask.to(dev["device"])
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=False):
                logits = model(img)
                loss = loss_fn(logits, mask)
            if not torch.isfinite(loss).item():
                return {"ok": False, "reason": "non_finite_loss", "updates": updates}
            loss.backward()
            gn = _unclipped_grad_norm(model)
            if not (gn == gn and gn < 1e12):
                return {"ok": False, "reason": "non_finite_grad_norm", "updates": updates}
            opt.step()
            for p in model.parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    return {"ok": False, "reason": "bad_params", "updates": updates}
            losses.append(float(loss.detach().item()))
            grad_norms.append(gn)
            m = meta if isinstance(meta, dict) else dict(meta)
            crop_keys.append("%s|%s|%s" % (m.get("sample_id"), m.get("crop_ix"), m.get("epoch")))
            updates += 1

    learned = bool(losses and losses[-1] < losses[0])
    strict_oom_ok = training_microbatch_oom(torch.cuda.OutOfMemoryError("cpu test"), strict_oom=True) == "strict_exit"

    bn_train = [m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]

    return {
        "ok": learned and strict_oom_ok,
        "updates": updates,
        "elapsed_active_s": round(time.time() - t0, 3),
        "max_updates": max_updates,
        "max_active_s": max_active_s,
        "sample_ids": sample_ids,
        "crop_keys_head": crop_keys[:8],
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "grad_norm_min": min(grad_norms) if grad_norms else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
        "finite_loss": all(torch.isfinite(torch.tensor(v)) for v in losses),
        "finite_grad_norm": all(torch.isfinite(torch.tensor(v)) for v in grad_norms),
        "strict_oom_handler_cpu": strict_oom_ok,
        "strict_oom_cuda_hardware": "pending",
        "production_settings": {
            "base_features": 32,
            "batch": 2,
            "lr": 0.001,
            "loss": "BCE+per_sample_dice",
            "clipping": False,
        },
        "bn_training_flags": bn_train,
        "device": "cpu",
    }


def run_bounded_cpu_probe_legacy_stub(**_: Any) -> Dict[str, Any]:
    """Smoke stub when no local data; not behavioral evidence."""
    return {"ok": False, "smoke_only": True, "reason": "use run_bounded_cpu_probe with data_root"}