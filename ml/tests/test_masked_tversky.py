import torch

from ml.losses.masked_tversky import masked_bce_tversky


def test_tversky_finite_backward():
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    target = (torch.rand(2, 1, 32, 32) > 0.95).float()
    valid = torch.ones_like(target)
    loss = masked_bce_tversky(logits, target, valid, beta=0.7, alpha=0.3)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
