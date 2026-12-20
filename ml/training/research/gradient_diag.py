"""Periodic gradient diagnostics — must not run every batch (training overhead)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from torch import nn


@dataclass
class GradientDiagConfig:
    every_n_optimizer_steps: int = 50
    log_layer_groups: bool = True
    log_loss_component_grads: bool = False  # expensive; off by default


@dataclass
class GradientDiagSnapshot:
    global_step: int
    grad_l2: float
    grad_inf: float
    grad_mean: float
    grad_std: float
    zero_grad_fraction: float
    nan_inf_count: int
    clipped: bool
    layer_norms: Dict[str, float] = field(default_factory=dict)


def _tensor_grad_stats(model: nn.Module) -> Dict[str, Any]:
    vals: List[float] = []
    nan_inf = 0
    n_el = 0
    n_zero = 0
    layer_norms: Dict[str, float] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            nan_inf += int((~torch.isfinite(g)).sum().item())
        flat = g.flatten()
        n_el += flat.numel()
        n_zero += int((flat == 0).sum().item())
        vals.append(float((g * g).sum().sqrt().item()))
        if name.startswith(("enc", "down", "bottleneck", "up", "dec", "out")):
            layer_norms[name.split(".")[0]] = layer_norms.get(name.split(".")[0], 0.0) + float(
                (g * g).sum().item()
            )
    for k in list(layer_norms):
        layer_norms[k] = layer_norms[k] ** 0.5
    if not vals:
        return {
            "grad_l2": 0.0,
            "grad_inf": 0.0,
            "grad_mean": 0.0,
            "grad_std": 0.0,
            "zero_grad_fraction": 1.0,
            "nan_inf_count": nan_inf,
            "layer_norms": layer_norms,
        }
    stacked = torch.tensor(vals)
    return {
        "grad_l2": float((stacked ** 2).sum().sqrt().item()),
        "grad_inf": float(stacked.max().item()),
        "grad_mean": float(stacked.mean().item()),
        "grad_std": float(stacked.std(unbiased=False).item()) if len(vals) > 1 else 0.0,
        "zero_grad_fraction": n_zero / max(n_el, 1),
        "nan_inf_count": nan_inf,
        "layer_norms": layer_norms,
    }


def maybe_record_gradient_diag(
    model: nn.Module,
    global_step: int,
    cfg: GradientDiagConfig,
    *,
    was_clipped: bool = False,
) -> Optional[GradientDiagSnapshot]:
    if cfg.every_n_optimizer_steps <= 0:
        return None
    if global_step % cfg.every_n_optimizer_steps != 0:
        return None
    stats = _tensor_grad_stats(model)
    layer_norms = stats.pop("layer_norms")
    return GradientDiagSnapshot(
        global_step=global_step,
        clipped=was_clipped,
        layer_norms=layer_norms if cfg.log_layer_groups else {},
        **stats,
    )