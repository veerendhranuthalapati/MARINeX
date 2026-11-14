"""Deterministic GpuSafetyWatcher thermal state-machine tests (no real GPU)."""

from __future__ import annotations

import itertools
import time
from unittest.mock import patch

import pytest
from dataclasses import replace

from ml.utils.gpu_safety import GpuSafetyWatcher, ThermalEmergency, load_policy


def _run_watcher(seq, *, resume_stable_s: float = 300.0, pause_c: float = 86.0):
    pol = replace(
        load_policy(),
        resume_stable_s=resume_stable_s,
        pause_c=pause_c,
        resume_c=80.0,
        emergency_stop_c=90.0,
    )
    clock = [1000.0]
    readings = iter(seq) if isinstance(seq, list) else itertools.cycle(seq)

    def _read():
        try:
            return next(readings)
        except StopIteration:
            return seq[-1] if isinstance(seq, list) and seq else 79.0

    def _sleep(dt):
        clock[0] += dt

    w = GpuSafetyWatcher(pol, log=lambda _: None, _reader=_read, _sleep=_sleep)
    with patch.object(time, "time", lambda: clock[0]):
        w.check()
    return w, clock


def test_85c_no_pause():
    w, _ = _run_watcher([85.0])
    assert w.pauses == 0


def test_86c_pauses():
    w, clock = _run_watcher([86.0] + [79.0] * 400)
    assert w.pauses == 1
    assert clock[0] - 1000.0 >= 300.0


def test_89c_remains_paused_until_cooldown():
    w, clock = _run_watcher([89.0, 84.0, 84.0, 79.0] + [79.0] * 400)
    assert w.pauses == 1
    assert clock[0] - 1000.0 >= 300.0


def test_80c_less_than_5_min_remains_paused():
    w, clock = _run_watcher([87.0] + [80.0] * 4 + [82.0, 80.0] + [80.0] * 400)
    assert w.pauses == 1
    assert clock[0] - 1000.0 >= 300.0


def test_cooldown_resets_when_temp_rises_above_resume():
    seq = [87.0, 80.0, 80.0, 82.0, 80.0] + [80.0] * 400
    w, clock = _run_watcher(seq, resume_stable_s=5.0)
    assert w.pauses == 1
    assert clock[0] - 1000.0 >= 5.0


def test_90c_emergency_no_pause_cycle(tmp_path, monkeypatch):
    from ml.utils import gpu_safety as gs

    latch = tmp_path / "latch.json"
    monkeypatch.setattr(gs, "LATCH_PATH", latch)
    pol = replace(load_policy(), emergency_stop_c=90.0, pause_c=86.0)
    w = GpuSafetyWatcher(pol, log=lambda _: None, _reader=lambda: 90.0, _sleep=lambda _: None)
    with pytest.raises(ThermalEmergency):
        w.check()
    assert latch.is_file()


def test_missing_temp_stays_paused():
    seq = [86.0, None, None, 79.0] + [79.0] * 400
    it = iter(seq)
    clock = [1000.0]

    def _read():
        try:
            return next(it)
        except StopIteration:
            return 79.0

    pol = replace(load_policy(), resume_stable_s=2.0)
    w = GpuSafetyWatcher(pol, log=lambda _: None, _reader=_read, _sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
    with patch.object(time, "time", lambda: clock[0]):
        w.check()
    assert w.pauses == 1
    assert clock[0] - 1000.0 >= 2.0


def test_80c_stable_5_min_resumes_fast_clock():
    w, clock = _run_watcher([86.0] + [79.0] * 400, resume_stable_s=5.0)
    assert w.pauses == 1
    elapsed = clock[0] - 1000.0
    assert 5.0 <= elapsed < 20.0
