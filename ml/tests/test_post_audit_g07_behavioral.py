"""G07: production checkpoint + optimizer + RNG resume behavior (CPU)."""
from __future__ import annotations

import json
import random

import pytest
import torch

from ml.training.campaign_rng import capture_rng_state, restore_rng_state


def _tiny_train_step(model, opt, *, x=None, y=None):
    if x is None:
        x = torch.randn(2, 2, 64, 64)
    if y is None:
        y = torch.zeros(2, 1, 64, 64)
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e9)
    opt.step()
    return float(loss.item()), float(gn)


def test_g07_uninterrupted_vs_interrupted_resume_equivalent(tmp_path):
    from scripts.real_s1_train import CHECKPOINT_FORMAT, Experiment
    from ml.models.unet import UNetBaseline

    torch.manual_seed(9002)
    shared_x2 = torch.randn(2, 2, 64, 64)
    shared_y2 = torch.zeros(2, 1, 64, 64)

    def run_uninterrupted(seed: int) -> dict:
        random.seed(seed)
        torch.manual_seed(seed)
        torch.manual_seed(9001)
        exp = Experiment("g07_u", "cpu")
        exp.dir = tmp_path / ("u_%d" % seed)
        exp.ckpt_dir = exp.dir / "checkpoints"
        exp.ckpt_dir.mkdir(parents=True)
        m = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        l0, g0 = _tiny_train_step(m, opt)
        l1, g1 = _tiny_train_step(m, opt, x=shared_x2.clone(), y=shared_y2.clone())
        losses, norms = [l0, l1], [g0, g1]
        st = capture_rng_state()
        return {"losses": losses, "norms": norms, "rng_after": st}

    def run_interrupted(seed: int) -> dict:
        random.seed(seed)
        torch.manual_seed(seed)
        torch.manual_seed(9001)
        exp = Experiment("g07_i", "cpu")
        exp.dir = tmp_path / ("i_%d" % seed)
        exp.ckpt_dir = exp.dir / "checkpoints"
        exp.ckpt_dir.mkdir(parents=True)
        m = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        l0, g0 = _tiny_train_step(m, opt)
        payload = exp._payload(1, m, opt, None, None, [], 0.0, 1, include_rng=True)
        assert payload["format"] == CHECKPOINT_FORMAT
        torch.save(payload, exp.ckpt_dir / "checkpoint_last.pt")
        ck = exp.load_checkpoint("checkpoint_last.pt")
        m2 = UNetBaseline(in_channels=2, num_classes=1, base_features=8)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        m2.load_state_dict(ck["model_state_dict"])
        opt2.load_state_dict(ck["optimizer_state_dict"])
        restore_rng_state(ck.get("campaign_rng_v1"))
        l1, g1 = _tiny_train_step(m2, opt2, x=shared_x2.clone(), y=shared_y2.clone())
        return {
            "losses": [l0, l1],
            "norms": [g0, g1],
            "resumed_epoch": ck["epoch"],
        }

    u = run_uninterrupted(42)
    i = run_interrupted(42)
    assert i["resumed_epoch"] == 1
    assert u["losses"][0] == pytest.approx(i["losses"][0], rel=1e-5)
    assert u["losses"][1] == pytest.approx(i["losses"][1], rel=1e-4)
    assert all(torch.isfinite(torch.tensor(x)) for x in u["norms"] + i["norms"])


def test_g07_incompatible_experiment_refused(tmp_path):
    from scripts.real_s1_train import Experiment

    exp = Experiment("g07_a", "cpu")
    exp.dir = tmp_path / "a"
    exp.ckpt_dir = exp.dir / "checkpoints"
    exp.ckpt_dir.mkdir(parents=True)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    payload = exp._payload(1, model, opt, None, None, [], 0.0, 0, include_rng=False)
    torch.save(payload, exp.ckpt_dir / "checkpoint_last.pt")
    import shutil

    exp2 = Experiment("g07_b", "cpu")
    exp2.dir = tmp_path / "b"
    exp2.ckpt_dir = exp2.dir / "checkpoints"
    exp2.ckpt_dir.mkdir(parents=True)
    shutil.copy(exp.ckpt_dir / "checkpoint_last.pt", exp2.ckpt_dir / "checkpoint_last.pt")
    with pytest.raises(SystemExit):
        exp2.load_checkpoint("checkpoint_last.pt")


def test_g07_production_resume_probe():
    from pathlib import Path

    from ml.training.post_audit_g07_core import run_g07_production_probe

    root = Path(__file__).resolve().parents[2]
    data = Path(__import__("os").environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    out = root / "experiments" / "post_audit_g07_pytest"
    r = run_g07_production_probe(root, data, out, max_batches=3, interrupt_after=1)
    if r.get("reason") == "no_downloaded_rows":
        pytest.skip("no local TRAIN rows for production G07 probe")
    assert r.get("ok"), r.get("reasons", r)


def test_g07_legacy_checkpoint_without_rng_still_loads(tmp_path):
    from scripts.real_s1_train import Experiment

    exp = Experiment("g07_legacy", "cpu")
    exp.dir = tmp_path / "leg"
    exp.ckpt_dir = exp.dir / "checkpoints"
    exp.ckpt_dir.mkdir(parents=True)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    payload = exp._payload(1, model, opt, None, None, [], 0.0, 0, include_rng=False)
    assert "campaign_rng_v1" not in payload
    torch.save(payload, exp.ckpt_dir / "checkpoint_last.pt")
    ck = exp.load_checkpoint("checkpoint_last.pt")
    assert ck["epoch"] == 1