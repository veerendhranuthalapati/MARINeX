"""CPU-only regression tests for closed-pause accounting and strict resume."""
import pytest
import ml.training.thermal_guard as thermal


@pytest.fixture
def setup_guard(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(thermal.time, 'time', lambda: clock[0])
    sensor = thermal.SimulatedTemperatureProvider()
    guard = thermal.ThermalGuard(thermal.ThermalGuardConfig(log_events=False), tmp_path,
                                 reader=sensor, require_sensor=False, log=lambda *_: None)
    return guard, sensor, clock


def test_normal_resume_and_repeated_closure(setup_guard):
    guard, sensor, clock = setup_guard
    sensor.set_sequence([86, 79, 79, 79])
    guard.poll_once(); clock[0] = 110
    for _ in range(3): guard.poll_once()
    assert guard.stats()['state'] == 'RUNNING'
    assert (guard.stats()['pauses'], guard.stats()['paused_s']) == (1, 10.0)
    with guard._cv:
        assert guard._finalize_pause() == 0
        assert guard._finalize_pause() == 0
    guard.close(); guard.close()
    assert (guard.stats()['pauses'], guard.stats()['paused_s']) == (1, 10.0)


def test_thermal_abort_counts_once_and_preserves_callback(setup_guard):
    guard, sensor, clock = setup_guard
    calls = []
    guard.set_abort_checkpoint(lambda: calls.append('abort'))
    sensor.set_sequence([86, 95, 96])
    guard.poll_once(); clock[0] = 110; guard.poll_once(); guard.poll_once()
    assert (guard.stats()['pauses'], guard.stats()['paused_s']) == (1, 10.0)
    assert guard.stats()['state'] == 'THERMAL_ABORT' and guard.stats()['latched']
    assert calls == ['abort'] and 'hard_stop>=95' in guard._transition_log[-1]
    with pytest.raises(thermal.ThermalAbort): guard.gate()
    guard.close(); guard.close()
    assert (guard.stats()['pauses'], guard.stats()['paused_s']) == (1, 10.0)


def test_sensor_abort_during_pause_counts_once(setup_guard):
    guard, sensor, clock = setup_guard
    sensor.set_sequence([86]); guard.poll_once(); clock[0] = 112
    sensor.set_fail_streak(4)
    for _ in range(4): guard.poll_once()
    assert (guard.stats()['pauses'], guard.stats()['paused_s']) == (1, 12.0)
    assert guard.stats()['state'] == 'SENSOR_ERROR_ABORT'
    assert 'sensor_fail_streak>=3' in guard._transition_log[-1]
    with pytest.raises(thermal.SensorAbort): guard.gate()


def test_abort_without_pause_does_not_count(setup_guard):
    guard, sensor, _ = setup_guard
    sensor.set_sequence([95, 96]); guard.poll_once(); guard.poll_once()
    assert (guard.stats()['pauses'], guard.stats()['paused_s']) == (0, 0.0)
    assert guard.stats()['state'] == 'THERMAL_ABORT'


def test_equal_80_resets_safe_poll_streak_then_repause_and_abort(setup_guard):
    guard, sensor, _ = setup_guard
    sensor.set_sequence([86, 79.9, 79.9, 80, 79.9, 79.9, 79.9, 86, 95])
    for _ in range(6): guard.poll_once()
    assert guard.stats()['latched']
    guard.poll_once(); assert guard.stats()['state'] == 'RUNNING'
    guard.poll_once(); assert guard.stats()['state'] == 'PAUSED_OVERHEAT'
    guard.poll_once(); assert guard.stats()['state'] == 'THERMAL_ABORT'
    assert guard.stats()['pauses'] == 2
