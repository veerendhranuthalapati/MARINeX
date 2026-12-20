"""
Persistent GPU thermal latch for REAL_S1 training (hysteresis + emergency abort).

State machine:
  RUNNING -> PAUSED_OVERHEAT (>= pause_c) -> RUNNING (< resume_c for N stable polls)
  Any state -> THERMAL_ABORT (>= hard_stop_c)
  Any state -> SENSOR_ERROR_ABORT (consecutive sensor failures)

CPU tests inject a simulated temperature provider; CUDA runs require a live sensor.
"""
from __future__ import annotations

import csv
import json
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "training" / "research" / "thermal_guard_defaults.yaml"

THERMAL_GUARD_ABORT_EXIT = 4
THERMAL_GUARD_SENSOR_EXIT = 5


class ThermalGuardError(RuntimeError):
    """Base thermal guard failure."""


class ThermalAbort(ThermalGuardError):
    """Emergency hard-stop (>= hard_stop_temperature_c)."""


class SensorAbort(ThermalGuardError):
    """Temperature sensor unavailable after repeated failures."""


class ThermalPreflightConflict(ThermalGuardError):
    """GPU reported limits conflict with configured pause threshold."""


class ThermalState(str, Enum):
    RUNNING = "RUNNING"
    PAUSED_OVERHEAT = "PAUSED_OVERHEAT"
    RESUMED = "RESUMED"
    THERMAL_ABORT = "THERMAL_ABORT"
    SENSOR_ERROR_ABORT = "SENSOR_ERROR_ABORT"


@dataclass
class ThermalGuardConfig:
    enabled: bool = True
    poll_interval_seconds: float = 2.0
    pause_temperature_c: float = 86.0
    resume_temperature_c: float = 80.0
    resume_stable_polls: int = 3
    hard_stop_temperature_c: float = 95.0
    sensor_error_limit: int = 3
    log_events: bool = True
    checkpoint_on_pause: bool = True
    device_index: int = 0

    @classmethod
    def from_dict(cls, raw: Optional[dict]) -> "ThermalGuardConfig":
        if not raw:
            return cls()
        data = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**data)

    def validate(self) -> None:
        if not (
            self.resume_temperature_c
            < self.pause_temperature_c
            < self.hard_stop_temperature_c
        ):
            raise ValueError(
                "need resume < pause < hard_stop, got %s/%s/%s"
                % (
                    self.resume_temperature_c,
                    self.pause_temperature_c,
                    self.hard_stop_temperature_c,
                )
            )


class TemperatureProvider(Protocol):
    def read(self) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """
        Return (core_temp_c, max_temp_c_or_none, error_message_or_none).
        Missing reading must use (None, None, reason) — never 0 as fake safe temp.
        """


class SimulatedTemperatureProvider:
    """Thread-safe injected readings for CPU tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._temps: List[float] = []
        self._index = 0
        self._failures = 0
        self._fail_streak = 0

    def set_sequence(self, temps: List[Optional[float]]) -> None:
        with self._lock:
            self._temps = list(temps)
            self._index = 0

    def set_fail_streak(self, n: int) -> None:
        with self._lock:
            self._fail_streak = n

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        with self._lock:
            if self._fail_streak > 0:
                self._fail_streak -= 1
                return None, None, "simulated_failure"
            if self._index >= len(self._temps):
                t = self._temps[-1] if self._temps else None
            else:
                t = self._temps[self._index]
                self._index += 1
            if t is None:
                return None, None, "simulated_none"
            return float(t), float(t), None


def _load_defaults_file() -> dict:
    if DEFAULT_CONFIG_PATH.is_file():
        return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def merge_thermal_guard_config(
    yaml_section: Optional[dict],
    *,
    pause_c: Optional[float] = None,
    resume_c: Optional[float] = None,
    emergency_c: Optional[float] = None,
) -> ThermalGuardConfig:
    base = _load_defaults_file().get("thermal_guard") or {}
    merged = {**base, **(yaml_section or {})}
    cfg = ThermalGuardConfig.from_dict(merged)
    if pause_c is not None and float(pause_c) < cfg.pause_temperature_c:
        cfg = ThermalGuardConfig(**{**asdict(cfg), "pause_temperature_c": float(pause_c)})
    if resume_c is not None and float(resume_c) < cfg.resume_temperature_c:
        cfg = ThermalGuardConfig(**{**asdict(cfg), "resume_temperature_c": float(resume_c)})
    if emergency_c is not None and float(emergency_c) < cfg.hard_stop_temperature_c:
        cfg = ThermalGuardConfig(
            **{**asdict(cfg), "hard_stop_temperature_c": float(emergency_c)}
        )
    cfg.validate()
    return cfg


class _NvmlProvider:
    def __init__(self, device_index: int) -> None:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.backend = "pynvml"

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        try:
            core = self._pynvml.nvmlDeviceGetTemperature(
                self._handle, self._pynvml.NVML_TEMPERATURE_GPU
            )
            max_t = None
            try:
                max_t = self._pynvml.nvmlDeviceGetTemperature(
                    self._handle, getattr(self._pynvml, "NVML_TEMPERATURE_MAX", 0)
                )
            except Exception:  # noqa: BLE001
                max_t = float(core)
            return float(core), float(max_t) if max_t is not None else None, None
        except Exception as exc:  # noqa: BLE001
            return None, None, str(exc)

    def close(self) -> None:
        try:
            self._pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


class _NsmiProvider:
    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self.backend = "nvidia-smi"

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    str(self.device_index),
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            line = out.stdout.strip().splitlines()[0]
            t = float(line)
            return t, t, None
        except Exception as exc:  # noqa: BLE001
            return None, None, str(exc)


def build_temperature_provider(
    device_index: int, injected: Optional[TemperatureProvider] = None
) -> Tuple[TemperatureProvider, str]:
    if injected is not None:
        return injected, "simulated"
    try:
        p = _NvmlProvider(device_index)
        return p, p.backend
    except Exception:  # noqa: BLE001
        return _NsmiProvider(device_index), "nvidia-smi"


def query_gpu_limits(device_index: int = 0) -> Dict[str, Any]:
    """Best-effort GPU identity and temperature limits."""
    info: Dict[str, Any] = {
        "device_index": device_index,
        "backend": "unknown",
        "name": None,
        "uuid": None,
        "temperature_gpu_c": None,
        "max_operating_c": None,
        "slowdown_c": None,
        "shutdown_c": None,
    }
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info["backend"] = "pynvml"
        info["name"] = pynvml.nvmlDeviceGetName(h)
        if isinstance(info["name"], bytes):
            info["name"] = info["name"].decode("utf-8", errors="replace")
        try:
            info["uuid"] = pynvml.nvmlDeviceGetUUID(h)
            if isinstance(info["uuid"], bytes):
                info["uuid"] = info["uuid"].decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
        info["temperature_gpu_c"] = float(
            pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        )
        try:
            info["slowdown_c"] = float(
                pynvml.nvmlDeviceGetTemperatureThreshold(
                    h, pynvml.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN
                )
            )
            info["max_operating_c"] = info["slowdown_c"]
        except Exception:  # noqa: BLE001
            pass
        try:
            info["shutdown_c"] = float(
                pynvml.nvmlDeviceGetTemperatureThreshold(
                    h, pynvml.NVML_TEMPERATURE_THRESHOLD_SHUTDOWN
                )
            )
        except Exception:  # noqa: BLE001
            pass
        pynvml.nvmlShutdown()
        return info
    except Exception:  # noqa: BLE001
        pass

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(device_index),
                "--query-gpu=name,uuid,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        parts = [x.strip() for x in out.stdout.strip().split(",")]
        info["backend"] = "nvidia-smi"
        if len(parts) >= 3:
            info["name"], info["uuid"], info["temperature_gpu_c"] = parts[0], parts[1], float(parts[2])
    except Exception:  # noqa: BLE001
        pass
    return info


def thermal_preflight(cfg: ThermalGuardConfig, device_index: int = 0) -> Dict[str, Any]:
    gpu = query_gpu_limits(device_index)
    report = {
        "gpu": gpu,
        "configured": asdict(cfg),
        "conflict": False,
        "conflict_reason": "",
    }
    max_op = gpu.get("slowdown_c") or gpu.get("max_operating_c")
    if max_op is not None and cfg.pause_temperature_c >= float(max_op):
        report["conflict"] = True
        report["conflict_reason"] = (
            "pause_temperature_c %.1f >= GPU reported slowdown/max operating %.1f"
            % (cfg.pause_temperature_c, float(max_op))
        )
    return report


@dataclass
class _GuardSnapshot:
    state: ThermalState = ThermalState.RUNNING
    latched: bool = False
    stable_polls: int = 0
    sensor_fail_streak: int = 0
    pause_incident_open: bool = False
    pauses: int = 0
    paused_s: float = 0.0
    pause_started: Optional[float] = None
    max_temp_c: Optional[float] = None
    last_core_c: Optional[float] = None
    last_max_c: Optional[float] = None
    epoch: int = 0
    global_step: int = 0


class ThermalGuard:
    """Background poller + blocking gate at safe training boundaries."""

    def __init__(
        self,
        config: ThermalGuardConfig,
        log_dir: Path,
        log: Callable[[str], None] = print,
        *,
        reader: Optional[TemperatureProvider] = None,
        require_sensor: bool = True,
    ) -> None:
        self.config = config
        self.log_dir = Path(log_dir)
        self.log = log
        self._require_sensor = require_sensor
        self._reader, self._backend = build_temperature_provider(config.device_index, reader)
        self._snap = _GuardSnapshot()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_logged_state: Optional[ThermalState] = None
        self._pause_checkpoint_fn: Optional[Callable[[], None]] = None
        self._abort_checkpoint_fn: Optional[Callable[[], None]] = None
        self._events_path = self.log_dir / "thermal_events.jsonl"
        self._csv_path = self.log_dir / "thermal_temperature.csv"
        self._summary_path = self.log_dir / "thermal_guard_summary.json"
        self._preflight: Dict[str, Any] = {}
        self._transition_log: List[str] = []

    @property
    def backend(self) -> str:
        return self._backend

    def set_training_context(self, *, epoch: int, global_step: int) -> None:
        with self._lock:
            self._snap.epoch = int(epoch)
            self._snap.global_step = int(global_step)

    def set_pause_checkpoint(self, fn: Optional[Callable[[], None]]) -> None:
        self._pause_checkpoint_fn = fn

    def set_abort_checkpoint(self, fn: Optional[Callable[[], None]]) -> None:
        self._abort_checkpoint_fn = fn

    def start(self, *, run_preflight: bool = True) -> Dict[str, Any]:
        if not self.config.enabled:
            return {"enabled": False}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if not self._csv_path.exists():
            with self._csv_path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(
                    [
                        "timestamp",
                        "gpu_index",
                        "core_temp_c",
                        "max_temp_c",
                        "state",
                        "epoch",
                        "global_step",
                        "reason",
                    ]
                )
        if run_preflight and self._require_sensor:
            self._preflight = thermal_preflight(self.config, self.config.device_index)
            if self._preflight.get("conflict"):
                raise ThermalPreflightConflict(self._preflight["conflict_reason"])
            gpu = self._preflight.get("gpu") or {}
            self.log(
                "thermal_guard: backend=%s gpu=%s pause=%.0fC resume=%.0fC hard_stop=%.0fC "
                "slowdown=%s shutdown=%s"
                % (
                    self._backend,
                    gpu.get("name"),
                    self.config.pause_temperature_c,
                    self.config.resume_temperature_c,
                    self.config.hard_stop_temperature_c,
                    gpu.get("slowdown_c"),
                    gpu.get("shutdown_c"),
                )
            )
        elif not self._require_sensor:
            self._preflight = {"gpu": {"backend": self._backend}, "simulated": True}

        self._thread = threading.Thread(target=self._poll_loop, name="thermal_guard", daemon=True)
        self._thread.start()
        return self._preflight

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._write_summary()

    def _write_summary(self) -> None:
        with self._lock:
            body = {
                "preflight": self._preflight,
                "backend": self._backend,
                "config": asdict(self.config),
                "pauses": self._snap.pauses,
                "paused_s": round(self._snap.paused_s, 2),
                "max_temp_c": self._snap.max_temp_c,
                "final_state": self._snap.state.value,
                "transitions": self._transition_log[-50:],
            }
        self.summary_path = self._summary_path
        self._summary_path.write_text(json.dumps(body, indent=2), encoding="utf-8")

    @property
    def temp(self) -> Optional[float]:
        with self._lock:
            return self._snap.last_core_c

    def stats(self) -> dict:
        with self._lock:
            return {
                "pauses": self._snap.pauses,
                "paused_s": round(self._snap.paused_s, 2),
                "max_temp_c": self._snap.max_temp_c,
                "state": self._snap.state.value,
                "latched": self._snap.latched,
                "policy_pause_c": self.config.pause_temperature_c,
                "policy_resume_c": self.config.resume_temperature_c,
                "policy_hard_stop_c": self.config.hard_stop_temperature_c,
            }

    def check(self) -> None:
        """Drop-in replacement for GpuSafetyWatcher.check()."""
        self.gate()

    def gate(self) -> None:
        if not self.config.enabled:
            return
        while True:
            with self._cv:
                self._raise_if_abort_locked()
                if not self._snap.latched:
                    return
                self._cv.wait(timeout=self.config.poll_interval_seconds)

    def _raise_if_abort_locked(self) -> None:
        if self._snap.state == ThermalState.THERMAL_ABORT:
            raise ThermalAbort("thermal_guard hard stop")
        if self._snap.state == ThermalState.SENSOR_ERROR_ABORT:
            raise SensorAbort("thermal_guard sensor error limit")

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            time.sleep(max(0.1, float(self.config.poll_interval_seconds)))

    def poll_once(self) -> None:
        """Process one temperature sample (public for CPU tests)."""
        self._poll_once()

    def _poll_once(self) -> None:
        core, max_t, err = self._reader.read()
        with self._cv:
            prev_state = self._snap.state
            if err or core is None:
                self._snap.sensor_fail_streak += 1
                self._record_sample(core, max_t, prev_state.value, "sensor_error:%s" % (err or ""))
                if self._snap.sensor_fail_streak >= self.config.sensor_error_limit:
                    self._enter_abort(
                        ThermalState.SENSOR_ERROR_ABORT,
                        "sensor_fail_streak>=%d" % self.config.sensor_error_limit,
                        core,
                    )
                return

            self._snap.sensor_fail_streak = 0
            self._snap.last_core_c = core
            self._snap.last_max_c = max_t
            use_t = max(core, max_t) if max_t is not None else core
            if self._snap.max_temp_c is None or use_t > self._snap.max_temp_c:
                self._snap.max_temp_c = use_t

            if use_t >= self.config.hard_stop_temperature_c:
                self._enter_abort(
                    ThermalState.THERMAL_ABORT,
                    "hard_stop>=%.0f" % self.config.hard_stop_temperature_c,
                    use_t,
                )
                self._record_sample(core, max_t, self._snap.state.value, "hard_stop")
                return

            cfg = self.config
            if self._snap.state in (
                ThermalState.THERMAL_ABORT,
                ThermalState.SENSOR_ERROR_ABORT,
            ):
                self._record_sample(core, max_t, self._snap.state.value, "latched_abort")
                return

            if self._snap.latched:
                if use_t < cfg.resume_temperature_c:
                    self._snap.stable_polls += 1
                else:
                    self._snap.stable_polls = 0
                if self._snap.stable_polls >= cfg.resume_stable_polls:
                    dt = self._finalize_pause()
                    self._snap.latched = False
                    self._snap.stable_polls = 0
                    self._set_state(
                        ThermalState.RESUMED,
                        use_t,
                        "resume stable %d polls<%.0fC paused %.1fs"
                        % (cfg.resume_stable_polls, cfg.resume_temperature_c, dt),
                    )
                    self._set_state(ThermalState.RUNNING, use_t, "running")
                else:
                    self._snap.state = ThermalState.PAUSED_OVERHEAT
                    self._maybe_log_state(ThermalState.PAUSED_OVERHEAT, use_t, "cooling")
            else:
                if use_t >= cfg.pause_temperature_c:
                    self._snap.latched = True
                    self._snap.pause_started = time.time()
                    self._snap.stable_polls = 0
                    if not self._snap.pause_incident_open:
                        self._snap.pause_incident_open = True
                        self._fire_pause_checkpoint()
                    self._set_state(
                        ThermalState.PAUSED_OVERHEAT,
                        use_t,
                        "pause>=%.0fC" % cfg.pause_temperature_c,
                    )
                else:
                    if self._snap.state != ThermalState.RUNNING:
                        self._set_state(ThermalState.RUNNING, use_t, "running")
                    else:
                        self._maybe_log_state(ThermalState.RUNNING, use_t, "")

            self._record_sample(core, max_t, self._snap.state.value, "")
            if self._snap.latched:
                self._cv.notify_all()

    def _fire_pause_checkpoint(self) -> None:
        if not self.config.checkpoint_on_pause or self._pause_checkpoint_fn is None:
            return
        try:
            self._pause_checkpoint_fn()
            self.log("thermal_guard: checkpoint_on_pause saved")
        except Exception as exc:  # noqa: BLE001
            self.log("thermal_guard: checkpoint_on_pause failed: %s" % exc)

    def _fire_abort_checkpoint(self) -> None:
        fn = self._abort_checkpoint_fn or self._pause_checkpoint_fn
        if fn is None:
            return
        try:
            fn()
            self.log("thermal_guard: abort checkpoint saved")
        except Exception as exc:  # noqa: BLE001
            self.log("thermal_guard: abort checkpoint failed: %s" % exc)

    def _finalize_pause(self) -> float:
        """Count a closed pause exactly once; caller holds the condition lock."""
        if self._snap.pause_started is None:
            return 0.0
        elapsed = max(0.0, time.time() - self._snap.pause_started)
        self._snap.paused_s += elapsed
        self._snap.pauses += 1
        self._snap.pause_started = None
        self._snap.pause_incident_open = False
        return elapsed

    def _enter_abort(self, state: ThermalState, reason: str, temp: Optional[float]) -> None:
        if self._snap.state in (ThermalState.THERMAL_ABORT, ThermalState.SENSOR_ERROR_ABORT):
            return
        self._finalize_pause()
        self._snap.latched = True
        self._fire_abort_checkpoint()
        self._set_state(state, temp, reason)
        self._cv.notify_all()

    def _set_state(self, state: ThermalState, temp: Optional[float], reason: str) -> None:
        prev = self._snap.state
        self._snap.state = state
        self._log_transition(prev, state, temp, reason)

    def _maybe_log_state(self, state: ThermalState, temp: Optional[float], reason: str) -> None:
        if self._last_logged_state != state:
            self._log_transition(self._last_logged_state or ThermalState.RUNNING, state, temp, reason)

    def _log_transition(
        self,
        prev: ThermalState,
        new: ThermalState,
        temp: Optional[float],
        reason: str,
    ) -> None:
        if prev == new and new != ThermalState.PAUSED_OVERHEAT:
            return
        if prev == new == ThermalState.PAUSED_OVERHEAT:
            return
        line = "%s -> %s   %s" % (
            prev.value if prev else "INIT",
            new.value,
            ("%.0f°C" % temp) if temp is not None else "sensor?",
        )
        if reason:
            line += " (%s)" % reason
        self._transition_log.append(line)
        self._last_logged_state = new
        if self.config.log_events:
            self.log("thermal_guard: " + line)
            self._append_event(new.value, temp, reason)

    def _append_event(self, state: str, temp: Optional[float], reason: str) -> None:
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "state": state,
            "temp_c": temp,
            "epoch": self._snap.epoch,
            "global_step": self._snap.global_step,
            "reason": reason,
            "backend": self._backend,
        }
        self._events_path.parent.mkdir(parents=True, exist_ok=True)
        with self._events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _record_sample(
        self,
        core: Optional[float],
        max_t: Optional[float],
        state: str,
        reason: str,
    ) -> None:
        if not self.config.log_events:
            return
        with self._csv_path.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(
                [
                    datetime.now(timezone.utc).isoformat(),
                    self.config.device_index,
                    core if core is not None else "",
                    max_t if max_t is not None else "",
                    state,
                    self._snap.epoch,
                    self._snap.global_step,
                    reason,
                ]
            )
