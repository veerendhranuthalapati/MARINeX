"""Optimizer factory for REAL_S1 research. Default AdamW matches legacy train path exactly."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn

# Legacy MARINeX REAL_S1 trainer used a single param group and PyTorch AdamW defaults.
_LEGACY_ADAMW_KW = {
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "amsgrad": False,
}


def legacy_adamw_param_groups(model: nn.Module) -> List[Dict[str, Any]]:
    """Same grouping as ``torch.optim.AdamW(model.parameters(), ...)`` in real_s1_train."""
    return [{"params": list(model.parameters())}]


def split_decay_param_groups(
    model: nn.Module, weight_decay: float
) -> List[Dict[str, Any]]:
    """Decay on weights only; biases and norm affine params excluded (research mode)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(
    model: nn.Module,
    name: str,
    *,
    lr: float,
    weight_decay: float = 1e-4,
    param_group_mode: str = "legacy",
    **extra: Any,
) -> torch.optim.Optimizer:
    """
    ``param_group_mode``:
    - ``legacy``: identical to historical ``AdamW(model.parameters(), lr, weight_decay=1e-4)``
    - ``no_decay_on_norm``: research AdamW/SGD grouping (not used for B0)
    """
    key = (name or "adamw").strip().lower()
    if param_group_mode == "legacy":
        groups = legacy_adamw_param_groups(model)
    elif param_group_mode == "no_decay_on_norm":
        groups = split_decay_param_groups(model, weight_decay)
    else:
        raise ValueError("unknown param_group_mode: %s" % param_group_mode)

    if key in ("adamw", "adam"):
        return torch.optim.AdamW(
            groups,
            lr=lr,
            weight_decay=weight_decay,
            betas=extra.get("betas", _LEGACY_ADAMW_KW["betas"]),
            eps=extra.get("eps", _LEGACY_ADAMW_KW["eps"]),
            amsgrad=extra.get("amsgrad", _LEGACY_ADAMW_KW["amsgrad"]),
        )
    if key in ("sgd", "sgd_nesterov"):
        return torch.optim.SGD(
            groups,
            lr=lr,
            momentum=float(extra.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=bool(extra.get("nesterov", key == "sgd_nesterov")),
        )
    if key == "lion":
        try:
            from lion_pytorch import Lion  # type: ignore
        except ImportError as exc:
            raise ImportError("lion optimizer requires lion-pytorch package") from exc
        return Lion(groups, lr=lr, weight_decay=weight_decay)
    if key == "radam":
        return torch.optim.RAdam(
            groups,
            lr=lr,
            weight_decay=weight_decay,
            betas=extra.get("betas", (0.9, 0.999)),
            eps=extra.get("eps", 1e-8),
        )
    raise ValueError("unsupported optimizer: %s" % name)


def adamw_legacy_equivalent(
    model: nn.Module, lr: float, weight_decay: float = 1e-4
) -> Tuple[torch.optim.AdamW, torch.optim.AdamW]:
    """Return (direct_legacy, factory_legacy) for parity checks."""
    direct = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    factory = build_optimizer(
        model, "adamw", lr=lr, weight_decay=weight_decay, param_group_mode="legacy"
    )
    assert isinstance(factory, torch.optim.AdamW)
    return direct, factory