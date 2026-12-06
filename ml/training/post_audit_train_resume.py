"""Shared campaign checkpoint resume semantics (used by trainer + G07 probe)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ml.training.campaign_rng import restore_rng_state


def apply_campaign_resume(
    load_ck: dict,
    *,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler,
    exp,
    selection: str,
    campaign_rng_checkpoint: bool,
    eval_pending: bool,
) -> Dict[str, Any]:
    done_epoch = int(load_ck["epoch"]) - (1 if eval_pending else 0)
    exp.reconcile_history(done_epoch)
    model.load_state_dict(load_ck["model_state_dict"])
    opt.load_state_dict(load_ck["optimizer_state_dict"])
    if sched is not None and (sched_st := load_ck.get("scheduler_state_dict")):
        sched.load_state_dict(sched_st)
    if scaler_st := load_ck.get("scaler_state_dict"):
        scaler.load_state_dict(scaler_st)
    if campaign_rng_checkpoint:
        restore_rng_state(load_ck.get("campaign_rng_v1"))
    start_epoch = done_epoch + 1
    best_dice = float(load_ck["best_val_dice"])
    best_epoch = int(load_ck["best_epoch"])
    exp.best_selection_key = load_ck.get("best_selection_key")
    if selection == "full_val" and best_epoch > 0 and exp.best_selection_key is None:
        raise SystemExit("full_val resume: checkpoint has no best_selection_key")
    history: List[dict] = load_ck.get("history") or []
    patience = max(0, start_epoch - 1 - best_epoch)
    return {
        "start_epoch": start_epoch,
        "best_dice": best_dice,
        "best_epoch": best_epoch,
        "patience": patience,
        "history": history,
        "done_epoch": done_epoch,
    }


def training_microbatch_oom(exc: BaseException, *, strict_oom: bool) -> str:
    """Mirror train_experiment OOM branch; returns action label."""
    oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )
    if not oom:
        raise exc
    if strict_oom:
        return "strict_exit"
    return "skip_microbatch"