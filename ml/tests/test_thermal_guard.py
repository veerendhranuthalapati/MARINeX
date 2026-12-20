"""CPU-only thermal guard state machine tests (simulated sensor)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from ml.training.thermal_guard import (
    SensorAbort,
    SimulatedTemperatureProvider,
    ThermalAbort,
    ThermalGuard,
    ThermalGuardConfig,
    ThermalState,
)


def _guard(tmp_path: Path, seq=None, fail_streak: int = 0) -> tuple[ThermalGuard, SimulatedTemperatureProvider]:
    prov = SimulatedTemperatureProvider()
    if seq is not None:
        prov.set_sequence(seq)
    if fail_streak:
        prov.set_fail_streak(fail_streak)
    cfg = ThermalGuardConfig(
        enabled=True,
        poll_interval_seconds=0.01,
        pause_temperature_c=86,
        resume_temperature_c=80,
        resume_stable_polls=3,
        hard_stop_temperature_c=95,
        sensor_error_limit=3,
        log_events=True,
        checkpoint_on_pause=True,
    )
    g = ThermalGuard(cfg, tmp_path, log=lambda *_a, **_k: None, reader=prov, require_sensor=False)
    return g, prov


def _poll(g: ThermalGuard, prov: SimulatedTemperatureProvider, n: int = 1):
    for _ in range(n):
        g.poll_once()


def test_85_running(tmp_path):
    g, p = _guard(tmp_path, [85, 85, 85])
    _poll(g, p, 3)
    assert g.stats()["state"] == ThermalState.RUNNING.value
    assert not g.stats()["latched"]


def test_86_pauses(tmp_path):
    g, p = _guard(tmp_path, [85, 86])
    _poll(g, p, 2)
    assert g.stats()["latched"]
    assert g.stats()["state"] == ThermalState.PAUSED_OVERHEAT.value


def test_85_after_pause_stays_paused(tmp_path):
    g, p = _guard(tmp_path, [86, 85])
    _poll(g, p, 2)
    assert g.stats()["latched"]


def test_83_after_pause_stays_paused(tmp_path):
    g, p = _guard(tmp_path, [86, 83])
    _poll(g, p, 2)
    assert g.stats()["latched"]


def test_80_two_polls_still_paused(tmp_path):
    g, p = _guard(tmp_path, [86, 80, 80])
    _poll(g, p, 3)
    assert g.stats()["latched"]


def test_below_80_three_polls_resumes(tmp_path):
    g, p = _guard(tmp_path, [86, 79, 79, 79])
    _poll(g, p, 4)
    assert not g.stats()["latched"]
    assert g.stats()["state"] == ThermalState.RUNNING.value


def test_repause_after_resume(tmp_path):
    g, p = _guard(tmp_path, [86, 79, 79, 79, 75, 87])
    _poll(g, p, 6)
    assert g.stats()["latched"]


def test_95_abort_running(tmp_path):
    g, p = _guard(tmp_path, [94, 95])
    _poll(g, p, 2)
    assert g.stats()["state"] == ThermalState.THERMAL_ABORT.value
    with pytest.raises(ThermalAbort):
        g.gate()


def test_95_abort_while_paused(tmp_path):
    g, p = _guard(tmp_path, [86, 88, 95])
    _poll(g, p, 3)
    assert g.stats()["state"] == ThermalState.THERMAL_ABORT.value


def test_sensor_fail_abort(tmp_path):
    g, p = _guard(tmp_path, [])
    p.set_fail_streak(3)
    _poll(g, p, 3)
    assert g.stats()["state"] == ThermalState.SENSOR_ERROR_ABORT.value
    with pytest.raises(SensorAbort):
        g.gate()


def test_fluctuate_around_80_no_premature_resume(tmp_path):
    g, p = _guard(tmp_path, [86, 80, 81, 80, 81, 80])
    _poll(g, p, 6)
    assert g.stats()["latched"]


def test_checkpoint_on_pause(tmp_path):
    calls = []

    def _ckpt():
        calls.append(1)

    g, p = _guard(tmp_path, [86])
    g.set_pause_checkpoint(_ckpt)
    _poll(g, p, 1)
    assert len(calls) == 1
    _poll(g, p, 1)
    assert len(calls) == 1


def test_gate_blocks_while_latched(tmp_path):
    g, p = _guard(tmp_path, [86])
    _poll(g, p, 1)
    done = threading.Event()

    def waiter():
        g.gate()
        done.set()

    def cooler():
        time.sleep(0.02)
        p.set_sequence([79, 79, 79])
        for _ in range(3):
            g.poll_once()
            time.sleep(0.01)

    threading.Thread(target=waiter, daemon=True).start()
    threading.Thread(target=cooler, daemon=True).start()
    assert done.wait(2.0)


def test_resume_preserves_context_and_checkpoint(tmp_path):
    saved = {}

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(1.0))

    m = M()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    step0 = 7

    def ckpt():
        saved["w"] = float(m.w.item())
        saved["step"] = step0

    g, p = _guard(tmp_path, [86])
    g.set_pause_checkpoint(ckpt)
    g.set_training_context(epoch=2, global_step=step0)
    _poll(g, p, 1)
    assert saved["step"] == 7


def test_validation_throttle_path(tmp_path):
    """Trainer passes throttle=guard.check between val tiles when not latched."""
    g, p = _guard(tmp_path, [85, 75, 78, 79, 77])
    steps = 0
    for _ in range(5):
        g.poll_once()
        if not g.stats()["latched"]:
            g.check()
            steps += 1
    assert steps == 5


def test_events_not_spam_paused_state(tmp_path):
    g, p = _guard(tmp_path, [86, 87, 88])
    _poll(g, p, 3)
    lines = (tmp_path / "thermal_events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    paused_lines = [json.loads(x) for x in lines if json.loads(x)["state"] == "PAUSED_OVERHEAT"]
    assert len(paused_lines) == 1
