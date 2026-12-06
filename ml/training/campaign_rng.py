"""Opt-in RNG capture for campaign checkpoints (legacy runs unchanged)."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional

import numpy as np


def capture_rng_state() -> Dict[str, Any]:
    import torch

    st: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    return st


def restore_rng_state(st: Optional[Dict[str, Any]]) -> None:
    if not st:
        return
    import torch

    if "python" in st:
        random.setstate(st["python"])
    if "numpy" in st:
        np.random.set_state(st["numpy"])
    if "torch_cpu" in st:
        torch.set_rng_state(st["torch_cpu"])
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda"])


def capture_dataset_rng(dataset) -> Dict[str, Any]:
    """Local augmentation streams also survive an epoch-boundary restart (workers=0)."""
    return {name: getattr(dataset, name).get_state()
            for name in ("rng", "brightness_rng") if hasattr(dataset, name)}


def restore_dataset_rng(dataset, state: Optional[Dict[str, Any]]) -> None:
    if state:
        for name, value in state.items():
            getattr(dataset, name).set_state(value)
