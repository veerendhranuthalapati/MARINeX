"""Overnight thermal policy tests (86/80/90 + stability windows)."""

from __future__ import annotations

import pytest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_policy_values():
    from ml.utils.gpu_safety import load_policy

    p = load_policy()
    assert (p.pause_c, p.resume_c, p.emergency_stop_c) == (86, 80, 90)
    assert p.max_pause_s == 900
    assert p.launch_stable_s == 600
    assert p.resume_stable_s == 120
    assert p.step_extra_cooldown_soft_c == 76
    assert p.step_extra_cooldown_ms_per_c == 35


def test_resume_requires_stable_window():
    from ml.utils.gpu_safety import GpuSafetyWatcher, load_policy

    pol = replace(load_policy(), resume_stable_s=2.0)
    times = [0.0]

    def _sleep(dt):
        times[0] += dt

    # pause at 87, then 79 for 3s (stable 2s required)
    seq = iter([87.0, 79.0, 79.0, 79.0])
    w = GpuSafetyWatcher(pol, log=lambda _: None, _reader=lambda: next(seq, 79.0), _sleep=_sleep)
    w.check()
    assert w.pauses == 1
    assert times[0] >= 2.0


def test_emergency_latch(tmp_path, monkeypatch):
    from ml.utils import gpu_safety as gs

    latch = tmp_path / "latch.json"
    monkeypatch.setattr(gs, "LATCH_PATH", latch)
    gs.clear_emergency_latch(manual_authorization="test")
    assert not gs.is_emergency_latched()
    gs.set_emergency_latch("unit test", 91.0)
    assert gs.is_emergency_latched()
    with pytest.raises(SystemExit):
        gs.assert_training_allowed()
    gs.clear_emergency_latch(manual_authorization="test clear")
