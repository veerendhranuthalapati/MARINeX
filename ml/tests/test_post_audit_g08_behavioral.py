"""G08: finite loss/grad, parameter health, strict-oom refusal (CPU path)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ml.models.unet import UNetBaseline


def test_g08_finite_loss_grad_norm_and_params():
    m = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randn(2, 2, 16, 16)
    y = (torch.rand(2, 1, 16, 16) > 0.7).float()
    opt.zero_grad(set_to_none=True)
    logits = m(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert torch.isfinite(loss).item()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1e9)
    assert torch.isfinite(torch.tensor(gn)).item()
    opt.step()
    for p in m.parameters():
        assert not torch.isnan(p).any()
        assert not torch.isinf(p).any()


def test_g08_tiny_train_learning_reduces_loss():
    m = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randn(4, 2, 16, 16)
    y = torch.ones(4, 1, 16, 16)
    losses = []
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]


def test_g08_strict_oom_handler_cpu():
    from ml.training.post_audit_train_resume import training_microbatch_oom

    assert training_microbatch_oom(torch.cuda.OutOfMemoryError("x"), strict_oom=True) == "strict_exit"
    assert training_microbatch_oom(RuntimeError("CUDA out of memory"), strict_oom=True) == "strict_exit"


def test_g08_probe_module():
    from pathlib import Path

    from ml.training.post_audit_g08_probe import run_bounded_cpu_probe

    root = Path(__file__).resolve().parents[2]
    r = run_bounded_cpu_probe(root, Path.home() / "marinex_data", max_updates=8, max_active_s=120.0)
    if r.get("reason") == "no_downloaded_rows":
        pytest.skip("no local TRAIN rows for production G08 probe")
    assert r.get("finite_loss")
    assert r.get("finite_grad_norm")
    assert r.get("strict_oom_handler_cpu")
    assert r.get("strict_oom_cuda_hardware") == "pending"
    assert r.get("production_settings", {}).get("base_features") == 32