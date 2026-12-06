"""G07 production interrupt/resume probe (CPU, bounded TRAIN scenes)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.amp import GradScaler, autocast

from ml.training.campaign_rng import capture_rng_state
from ml.training.post_audit_train_resume import apply_campaign_resume


def _state_dict_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _meta_digest(metas: List[dict]) -> str:
    blob = json.dumps(metas, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _train_one_batch(
    img,
    mask,
    meta,
    *,
    model,
    loss_fn,
    opt,
    scaler,
    device: str,
    use_amp: bool,
) -> Tuple[float, float, dict]:
    img = img.to(device)
    mask = mask.to(device)
    opt.zero_grad(set_to_none=True)
    with autocast("cuda", enabled=use_amp):
        logits = model(img)
        loss = loss_fn(logits, mask)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            gn_sq += float(p.grad.data.norm(2).item() ** 2)
    scaler.step(opt)
    scaler.update()
    gn = gn_sq ** 0.5
    m = meta if isinstance(meta, dict) else dict(meta)
    return float(loss.detach().item()), gn, m


def run_g07_production_probe(
    repo: Path,
    data_root: Path,
    work_dir: Path,
    *,
    seed: int = 42,
    max_batches: int = 3,
    interrupt_after: int = 1,
) -> Dict[str, Any]:
    from scripts.real_s1_train import (
        BCEWithDiceLoss,
        Experiment,
        MANIFEST_CSV,
        SPLIT_JSON,
        _pick_tiny_scenes,
        available_rows,
        build_model,
        device_info,
        seed_all,
    )
    from ml.data.real.dataset import RealS1Dataset
    from ml.models.unet import UNetBaseline

    manifest = repo / MANIFEST_CSV
    split_path = repo / SPLIT_JSON
    if not manifest.is_file() or not split_path.is_file():
        return {"ok": False, "reason": "manifest_or_split_missing"}
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split_map = {sid: part.upper() for part, ids in split["splits"].items() for sid in ids}
    rows = available_rows(manifest)
    if not rows:
        return {"ok": False, "reason": "no_downloaded_rows"}
    train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
    train_rows = _pick_tiny_scenes(sorted(train_rows, key=lambda x: x.sample_id), max(2, max_batches))

    def build_stack() -> Dict[str, Any]:
        seed_all(seed)
        exp = Experiment("g07_prod_chain", "cpu", experiments_root=work_dir)
        exp.dir.mkdir(parents=True, exist_ok=True)
        exp.ckpt_dir.mkdir(parents=True, exist_ok=True)
        exp.cfg = {
            "tile": 256,
            "crops_per_image": 4,
            "positive_fraction": 0.5,
            "batch_size": 2,
            "grad_accumulation": 1,
            "model": {"base_features": 32},
            "lr": 0.001,
            "dice_mode": "per_sample",
            "pos_weight": -1.0,
            "amp": False,
            "epochs": 30,
        }
        exp.best_selection_key = ("0.0", "0.0", "0.0")
        dev = device_info("cpu")
        model = build_model("unet", in_channels=2, num_classes=1, base_features=32).to(dev["device"])
        loss_fn = BCEWithDiceLoss(pos_weight=0.0, dice_mode="per_sample").to(dev["device"])
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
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
        ds.set_epoch(1)
        loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
        return {
            "exp": exp,
            "model": model,
            "loss_fn": loss_fn,
            "opt": opt,
            "sched": sched,
            "scaler": scaler,
            "ds": ds,
            "loader": loader,
            "dev": dev,
        }

    def run_uninterrupted() -> Dict[str, Any]:
        st = build_stack()
        losses, metas, norms = [], [], []
        it = iter(st["loader"])
        for _ in range(max_batches):
            img, mask, meta = next(it)
            l, g, m = _train_one_batch(
                img, mask, meta,
                model=st["model"], loss_fn=st["loss_fn"], opt=st["opt"],
                scaler=st["scaler"], device=st["dev"]["device"], use_amp=False,
            )
            losses.append(l)
            norms.append(g)
            metas.append(m)
        draws = [float(np.random.random()), float(torch.rand(1).item())]
        return {"losses": losses, "norms": norms, "metas": metas, "rng_draws": draws}

    def run_interrupt_resume() -> Dict[str, Any]:
        st = build_stack()
        losses, metas, norms = [], [], []
        it = iter(st["loader"])
        for step in range(max_batches):
            img, mask, meta = next(it)
            if step == interrupt_after:
                payload = st["exp"]._payload(
                    1,
                    st["model"],
                    st["opt"],
                    st["sched"],
                    st["scaler"],
                    [],
                    0.12,
                    0,
                    include_rng=True,
                )
                payload["best_selection_key"] = st["exp"].best_selection_key
                model_sha_at_save = _state_dict_sha(st["model"])
                torch.save(payload, st["exp"].ckpt_dir / "checkpoint_last.pt")
                ck = st["exp"].load_checkpoint("checkpoint_last.pt")
                model2 = UNetBaseline(in_channels=2, num_classes=1, base_features=32).to(st["dev"]["device"])
                opt2 = torch.optim.AdamW(model2.parameters(), lr=0.001, weight_decay=1e-4)
                sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=30)
                scaler2 = GradScaler("cuda", enabled=False)
                apply_campaign_resume(
                    ck,
                    model=model2,
                    opt=opt2,
                    sched=sched2,
                    scaler=scaler2,
                    exp=st["exp"],
                    selection="full_val",
                    campaign_rng_checkpoint=True,
                    eval_pending=False,
                )
                if model_sha_at_save != _state_dict_sha(model2):
                    return {"error": "model_sha_mismatch_after_resume"}
                st["model"], st["opt"], st["scaler"] = model2, opt2, scaler2
            l, g, m = _train_one_batch(
                img, mask, meta,
                model=st["model"], loss_fn=st["loss_fn"], opt=st["opt"],
                scaler=st["scaler"], device=st["dev"]["device"], use_amp=False,
            )
            losses.append(l)
            norms.append(g)
            metas.append(m)
        draws = [float(np.random.random()), float(torch.rand(1).item())]
        return {"losses": losses, "norms": norms, "metas": metas, "rng_draws": draws}

    full = run_uninterrupted()
    chained = run_interrupt_resume()
    if chained.get("error"):
        return {"ok": False, "reasons": [chained["error"]]}
    ok = True
    reasons: List[str] = []
    for i, (a, b) in enumerate(zip(full["losses"], chained["losses"])):
        if abs(a - b) > 1e-4:
            reasons.append("loss_chain_mismatch@%d" % i)
            ok = False
    if full["rng_draws"] != chained["rng_draws"]:
        reasons.append("rng_draw_mismatch_after_resume")
        ok = False
    if full["metas"] and chained["metas"]:
        if _meta_digest(full["metas"]) != _meta_digest(chained["metas"]):
            reasons.append("crop_meta_digest_mismatch")
            ok = False

    return {
        "ok": ok,
        "reasons": reasons,
        "uninterrupted_losses": full["losses"],
        "chained_losses": chained["losses"],
        "crop_meta_digest": _meta_digest(full["metas"]),
        "rng_restored": full["rng_draws"] == chained["rng_draws"],
        "production": {
            "base_features": 32,
            "batch": 2,
            "lr": 0.001,
            "loss": "BCE+per_sample_dice",
            "dataset": "RealS1Dataset",
            "resume_fn": "apply_campaign_resume",
            "loader_continuation": "single_iterator",
        },
        "elapsed_s": time.time(),
    }