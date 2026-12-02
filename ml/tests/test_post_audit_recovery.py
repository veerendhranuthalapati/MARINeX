import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.training.campaign_rng import capture_rng_state, restore_rng_state


def test_rng_roundtrip_cpu():
    import random
    random.seed(1)
    torch.manual_seed(3)
    _ = random.random()
    _ = float(torch.rand(1))
    st = capture_rng_state()
    expected_next = random.random()
    diverge = random.random()
    assert diverge != expected_next
    restore_rng_state(st)
    assert random.random() == expected_next


def test_checkpoint_payload_optional_rng(tmp_path, monkeypatch):
    from scripts.real_s1_train import Experiment, CHECKPOINT_FORMAT

    exp_dir = tmp_path / "tiny_rng"
    exp = Experiment("tiny_rng", "cpu")
    exp.dir = exp_dir
    exp.ckpt_dir = exp_dir / "checkpoints"
    exp.ckpt_dir.mkdir(parents=True)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    payload = exp._payload(1, model, opt, None, None, [], 0.0, 0, include_rng=True)
    assert payload["format"] == CHECKPOINT_FORMAT
    assert "campaign_rng_v1" in payload
    torch.save(payload, exp.ckpt_dir / "checkpoint_last.pt")
    ck = exp.load_checkpoint("checkpoint_last.pt")
    assert "campaign_rng_v1" in ck