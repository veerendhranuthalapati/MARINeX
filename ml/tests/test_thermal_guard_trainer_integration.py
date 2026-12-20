"""Integration: real_s1_train safety watcher + simulated sensor (CPU gate path)."""

from __future__ import annotations

import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.training.thermal_guard import SimulatedTemperatureProvider
from scripts import real_s1_train as rst


def test_no_training_step_while_latched(tmp_path):
    """Gate blocks a synthetic train/val step until latch clears (simulated sensor)."""
    from ml.training.thermal_guard import ThermalGuard, ThermalGuardConfig

    prov = SimulatedTemperatureProvider()
    prov.set_sequence([86])
    cfg = ThermalGuardConfig(enabled=True, resume_stable_polls=3)
    safety = ThermalGuard(
        cfg, tmp_path, log=lambda *_a, **_k: None, reader=prov, require_sensor=False
    )
    safety.poll_once()
    assert safety.stats()["latched"]
    progressed = {"n": 0}

    def train_step():
        safety.gate()
        progressed["n"] += 1

    import threading
    import time

    t = threading.Thread(target=train_step, daemon=True)
    t.start()
    time.sleep(0.05)
    assert progressed["n"] == 0
    prov.set_sequence([79, 79, 79])
    for _ in range(3):
        safety.poll_once()
    t.join(timeout=1.0)
    assert progressed["n"] == 1


def test_make_safety_watcher_uses_guard_not_legacy(tmp_path):
    args = Namespace(
        thermal_pause_c=None,
        thermal_resume_c=None,
        thermal_emergency_c=None,
        _thermal_guard_yaml={"enabled": True, "resume_stable_polls": 3},
    )
    prov = SimulatedTemperatureProvider()
    prov.set_sequence([75])
    w = rst.make_safety_watcher(
        args,
        None,
        log=lambda *_a, **_k: None,
        device="cuda",
        log_dir=tmp_path,
        _reader=prov,
    )
    from ml.training.thermal_guard import ThermalGuard

    assert isinstance(w, ThermalGuard)
