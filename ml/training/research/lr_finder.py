"""
Learning-rate range test (Part 3) — TRAIN-only, log-spaced LR schedule.

Not wired into default training; invoked explicitly from a research entrypoint.
Does not select final models from training loss alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch
from torch import nn


@dataclass
class LRFinderConfig:
    lr_min: float = 1e-7
    lr_max: float = 1.0
    num_steps: int = 200
    smooth_beta: float = 0.98
    grad_clip_norm: Optional[float] = None


@dataclass
class LRFinderStep:
    step: int
    lr: float
    total_loss: float
    bce_loss: float
    dice_loss: float
    grad_norm_l2: float
    grad_norm_inf: float
    param_update_norm: float
    nan_inf: bool


@dataclass
class LRFinderResult:
    steps: List[LRFinderStep] = field(default_factory=list)
    lr_at_first_drop: Optional[float] = None
    lr_before_divergence: Optional[float] = None
    notes: str = ""


def log_lr_schedule(cfg: LRFinderConfig) -> List[float]:
    lo, hi, n = cfg.lr_min, cfg.lr_max, max(2, cfg.num_steps)
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def run_lr_finder(
    model: nn.Module,
    loss_fn: nn.Module,
    batch_fn: Callable[[], tuple],
    optimizer_factory: Callable[[List[torch.nn.Parameter], float], torch.optim.Optimizer],
    device: str,
    cfg: Optional[LRFinderConfig] = None,
) -> LRFinderResult:
    """Short TRAIN-only probe; mutates model — caller must re-init weights after."""
    cfg = cfg or LRFinderConfig()
    schedule = log_lr_schedule(cfg)
    result = LRFinderResult()
    opt = optimizer_factory(list(model.parameters()), schedule[0])
    model.train()
    smooth_loss = None
    best_loss = float("inf")
    lr_first_drop = None
    for i, lr in enumerate(schedule):
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        inputs, targets = batch_fn()
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss_out = loss_fn(logits, targets)
        if isinstance(loss_out, dict):
            total = loss_out["total"]
            bce = float(loss_out.get("bce", total.detach()))
            dice = float(loss_out.get("dice", 0.0))
        else:
            total = loss_out
            bce = float(total.detach())
            dice = 0.0
        if not torch.isfinite(total):
            result.steps.append(
                LRFinderStep(i, lr, float("nan"), bce, dice, 0.0, 0.0, 0.0, True)
            )
            result.lr_before_divergence = schedule[max(0, i - 1)]
            result.notes = "diverged at step %d lr=%g" % (i, lr)
            break
        total.backward()
        gn_l2 = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
        gn_inf = max((p.grad.abs().max().item() for p in model.parameters() if p.grad is not None), default=0.0)
        if cfg.grad_clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        with torch.no_grad():
            upd_sq = 0.0
            for p in model.parameters():
                if p.grad is None:
                    continue
                upd_sq += (p.grad.detach() ** 2).sum().item()
            upd_norm = upd_sq ** 0.5
        opt.step()
        lv = float(total.detach())
        if smooth_loss is None:
            smooth_loss = lv
        else:
            smooth_loss = cfg.smooth_beta * smooth_loss + (1 - cfg.smooth_beta) * lv
        if lv < best_loss * 0.9 and lr_first_drop is None:
            lr_first_drop = lr
        best_loss = min(best_loss, lv)
        result.steps.append(
            LRFinderStep(i, lr, lv, bce, dice, float(gn_l2), float(gn_inf), upd_norm, False)
        )
    result.lr_at_first_drop = lr_first_drop
    return result