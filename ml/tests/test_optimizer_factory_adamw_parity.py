"""AdamW factory must match direct torch.optim.AdamW(model.parameters(), ...)"""
import copy

import torch
from torch import nn

from ml.training.research.optim_factory import build_optimizer
from ml.models.unet import UNetBaseline


def _one_step(model_a: nn.Module, opt_a: torch.optim.Optimizer, *, seed: int) -> None:
    torch.manual_seed(seed)
    x = torch.randn(2, 2, 64, 64)
    y = torch.zeros(2, 1, 64, 64)
    opt_a.zero_grad(set_to_none=True)
    logits = model_a(x)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    opt_a.step()


def test_adamw_factory_matches_direct_legacy():
    torch.manual_seed(0)
    m1 = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
    torch.manual_seed(0)
    m2 = copy.deepcopy(m1)
    direct = torch.optim.AdamW(m1.parameters(), lr=1e-3, weight_decay=1e-4)
    factory = build_optimizer(m2, "adamw", lr=1e-3, weight_decay=1e-4, param_group_mode="legacy")
    _one_step(m1, direct, seed=123)
    _one_step(m2, factory, seed=123)
    for k in m1.state_dict():
        assert torch.allclose(m1.state_dict()[k], m2.state_dict()[k], rtol=0, atol=0)


def test_build_optimizer_legacy_param_group_count():
    m = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
    opt = build_optimizer(m, "adamw", lr=1e-3, weight_decay=1e-4, param_group_mode="legacy")
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == 1e-4