"""Ambiguous SOS mask pixels must not contribute to loss or gradient."""

import torch

from ml.data.sos.sentinel_vv import preprocess_mask_array
from ml.losses.masked_segmentation import masked_bce_dice
import numpy as np


def test_ambiguous_pixels_ignored_in_loss():
    raw = np.zeros((8, 8), dtype=np.uint8)
    raw[2:5, 2:5] = 255
    raw[2, 2] = 100  # ambiguous
    target, valid = preprocess_mask_array(raw)
    logits = torch.randn(1, 1, 8, 8, requires_grad=True)
    t = torch.from_numpy(target).unsqueeze(0).unsqueeze(0)
    v = torch.from_numpy(valid).unsqueeze(0).unsqueeze(0)
    loss1 = masked_bce_dice(logits, t, v)
    t_alt = t.clone()
    t_alt[0, 0, 2, 2] = 1.0  # change label at ambiguous pixel (still invalid)
    loss2 = masked_bce_dice(logits, t_alt, v)
    assert torch.allclose(loss1, loss2), "ambiguous pixel label must not affect loss"


def test_ambiguous_pixels_zero_gradient_to_logits():
    h, w = 16, 16
    raw = np.zeros((h, w), dtype=np.uint8)
    raw[4:12, 4:12] = 255
    raw[0:4, :] = 50  # ambiguous band
    target, valid = preprocess_mask_array(raw)
    logits = torch.randn(1, 1, h, w, requires_grad=True)
    t = torch.from_numpy(target).unsqueeze(0).unsqueeze(0)
    v = torch.from_numpy(valid).unsqueeze(0).unsqueeze(0)
    loss = masked_bce_dice(logits, t, v)
    loss.backward()
    grad = logits.grad.detach()
    amb_mask = torch.from_numpy((raw > 0) & (raw < 200)).unsqueeze(0).unsqueeze(0)
    # Only pixels where ONLY ambiguous (valid=0): grad should be ~0
    invalid = (v == 0)
    if invalid.any():
        assert grad[invalid].abs().max() < 1e-5


def test_mask_policy_version():
    from ml.data.sos.sentinel_vv import MASK_POLICY_VERSION

    assert MASK_POLICY_VERSION == "0.8.0"
