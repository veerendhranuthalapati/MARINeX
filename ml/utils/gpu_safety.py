"""GPU thermal safety shared by every REAL_S1 GPU script.

Limits come only from ``configs/gpu_safety.yaml``; callers may tighten them but
``load_policy`` refuses looser overrides. ``GpuSafetyWatcher`` streams
``nvidia-smi -lms`` in a daemon thread and its ``check()`` hook is called
between GPU work items:

* temp >= emergency_stop_c            -> latch + raise ``ThermalEmergency``
* temp >= pause_c (or reading stale)  -> block until <= resume_c for resume_stable_s
* a pause longer than max_pause_s     -> latch + raise ``ThermalEmergency``

Pure execution pacing: it never changes data order, math or outputs.
Exit code ``THERMAL_EXIT_CODE`` tells the supervisor to cool down (manual restart).
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "gpu_safety.yaml"
THERMAL_EXIT_CODE = 3
LATCH_PATH = ROOT / "artifacts" / "ml_v2" / "thermal_emergency_latch.json"


class ThermalEmergency(RuntimeError):
    """GPU reached the emergency limit (or stayed hot too long)."""


@dataclass(frozen=True)
class GpuSafetyPolicy:
    pause_c: float
    resume_c: float
    emergency_stop_c: float
    max_pause_s: float
    launch_stable_s: float
    resume_stable_s: float
    poll_interval_ms: int
    stale_reading_s: float
    supervisor_cooldown_c: float
    supervisor_min_cooldown_s: float
    supervisor_max_emergency_stops: int
    supervisor_latch_cooldown_s: float
    step_extra_cooldown_soft_c: float  # pacing: extra per-step sleep when temp above this
    step_extra_cooldown_ms_per_c: float

    def as_dict(self) -> dict:
        return asdict(self)


def load_policy(path: Path = CONFIG_PATH, pause_c: Optional[float] = None,
                resume_c: Optional[float] = None,
                emergency_stop_c: Optional[float] = None) -> GpuSafetyPolicy:
    """Policy from the YAML; optional overrides may only be stricter (lower)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = {
        "launch_stable_s": 600.0,
        "resume_stable_s": 300.0,
        "supervisor_latch_cooldown_s": 300.0,
        "step_extra_cooldown_soft_c": 0.0,
        "step_extra_cooldown_ms_per_c": 0.0,
    }
    pol = GpuSafetyPolicy(**{k: raw.get(k, defaults.get(k)) for k in GpuSafetyPolicy.__dataclass_fields__})
    over = {"pause_c": pause_c, "resume_c": resume_c, "emergency_stop_c": emergency_stop_c}
    for k, v in over.items():
        if v is None:
            continue
        if float(v) <= 0:
            raise ValueError("%s=%s would disable a thermal safeguard; refused" % (k, v))
        if float(v) > getattr(pol, k):
            raise ValueError("%s=%s is looser than %s in %s; refused"
                             % (k, v, getattr(pol, k), path))
        pol = replace(pol, **{k: float(v)})
    if not (pol.resume_c < pol.pause_c < pol.emergency_stop_c):
        raise ValueError("need resume_c < pause_c < emergency_stop_c, got %s/%s/%s"
                         % (pol.resume_c, pol.pause_c, pol.emergency_stop_c))
    return pol


def read_gpu_temp_once() -> Optional[float]:
    """Single nvidia-smi read (supervisor / tests); None when unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def is_emergency_latched() -> bool:
    return LATCH_PATH.is_file()


def read_emergency_latch() -> Optional[dict]:
    if not LATCH_PATH.is_file():
        return None
    try:
        return json.loads(LATCH_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"error": "unreadable latch"}


def set_emergency_latch(reason: str, temp: Optional[float] = None, *, events_path: Optional[Path] = None) -> None:
    LATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "latched_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "temp_c": temp,
        "requires_manual_clear": True,
    }
    LATCH_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_thermal_event("emergency_stop", temp, reason, events_path)


def clear_emergency_latch(*, manual_authorization: str = "") -> None:
    """Manual only — training scripts never call this."""
    if LATCH_PATH.is_file():
        LATCH_PATH.unlink()
    ack = ROOT / "artifacts" / "ml_v2" / "thermal_latch_cleared.json"
    ack.parent.mkdir(parents=True, exist_ok=True)
    ack.write_text(json.dumps({
        "cleared_at": datetime.now(timezone.utc).isoformat(),
        "authorization_note": manual_authorization,
    }, indent=2), encoding="utf-8")


def assert_training_allowed() -> None:
    if is_emergency_latched():
        lat = read_emergency_latch()
        raise SystemExit(
            "THERMAL EMERGENCY LATCHED — manual inspection and reauthorisation required. "
            f"See {LATCH_PATH}: {lat}"
        )


def log_thermal_event(
    kind: str,
    temp_c: Optional[float],
    detail: str,
    events_path: Optional[Path],
) -> None:
    if events_path is None:
        return
    events_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": kind,
        "temp_c": temp_c,
        "detail": detail,
    }
    with events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def wait_temp_stable(
    policy: GpuSafetyPolicy,
    *,
    threshold_c: Optional[float] = None,
    duration_s: Optional[float] = None,
    max_wait_s: Optional[float] = None,
    log: Callable[[str], None] = print,
    reader: Optional[Callable[[], Optional[float]]] = None,
    events_path: Optional[Path] = None,
    abort_check: Optional[Callable[[], Optional[str]]] = None,
) -> float:
    """
    Block until GPU temp stays <= threshold_c for duration_s (fails on stale readings).
    Returns the temperature that completed the window.
    """
    threshold = policy.resume_c if threshold_c is None else threshold_c
    duration = policy.launch_stable_s if duration_s is None else duration_s
    read = reader or read_gpu_temp_once
    poll = max(1.0, policy.poll_interval_ms / 1000.0)
    stable_start: Optional[float] = None
    started = time.time()
    cap = max_wait_s if max_wait_s is not None else (duration + policy.max_pause_s + 120.0)
    log("[thermal] waiting for <= %.0fC stable for %.0fs before proceed (max_wait=%.0fs)"
        % (threshold, duration, cap))
    while True:
        if time.time() - started > cap:
            raise ThermalEmergency(
                "stability wait exceeded %.0fs (never held <=%.0fC for %.0fs)" % (cap, threshold, duration)
            )
        if abort_check is not None:
            why = abort_check()
            if why:
                raise SystemExit(why)
        t = read()
        if t is None:
            stable_start = None
            log("[thermal] telemetry stale/missing — reset stability clock")
            log_thermal_event("telemetry_stale", None, "reset stability clock", events_path)
        elif t >= policy.emergency_stop_c:
            set_emergency_latch("prelaunch >= emergency_stop_c", t, events_path=events_path)
            raise ThermalEmergency("GPU %.0fC >= emergency %.0fC before launch" % (t, policy.emergency_stop_c))
        elif t <= threshold:
            if stable_start is None:
                stable_start = time.time()
                log("[thermal] stability window started at %.0fC" % t)
            elif time.time() - stable_start >= duration:
                log("[thermal] stability OK: %.0fC for %.0fs" % (t, duration))
                log_thermal_event("launch_stable_ok", t, f"stable {duration}s", events_path)
                return t
        else:
            if stable_start is not None:
                log("[thermal] %.0fC > %.0fC — reset stability clock" % (t, threshold))
                log_thermal_event("stability_reset", t, f">{threshold}C", events_path)
            stable_start = None
        time.sleep(poll)


class GpuSafetyWatcher:
    """nvidia-smi stream + blocking ``check()`` hook. ``samples`` holds
    (time, temp_c, power_w, util_pct, mem_used_mb)."""

    def __init__(self, policy: GpuSafetyPolicy, log: Callable[[str], None] = print,
                 on_pause_state: Optional[Callable[[bool], None]] = None,
                 on_pause_tick: Optional[Callable[[dict], None]] = None,
                 events_path: Optional[Path] = None,
                 _reader: Optional[Callable[[], Optional[float]]] = None,
                 _sleep: Callable[[float], None] = time.sleep):
        self.policy = policy
        self.log = log
        self.on_pause_state = on_pause_state
        self.on_pause_tick = on_pause_tick
        self.events_path = events_path
        self.thermal_events: List[dict] = []
        self.samples: List[Tuple[float, float, float, float, float]] = []
        self.pauses, self.paused_s, self.max_temp = 0, 0.0, None
        self._sleep = _sleep
        self._reader = _reader
        self._proc = None
        if _reader is None:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "-lms", str(int(policy.poll_interval_ms))],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            threading.Thread(target=self._read, daemon=True).start()
            deadline = time.time() + 10
            while not self.samples and time.time() < deadline:
                time.sleep(0.2)

    def _read(self):
        for line in self._proc.stdout:
            parts = [x.strip() for x in line.split(",")]
            try:
                t = float(parts[0])
            except (ValueError, IndexError):
                continue
            vals = []
            for x in parts[1:4]:
                try:
                    vals.append(float(x))
                except ValueError:
                    vals.append(float("nan"))
            self._push(t, *vals)

    def _push(self, t, p=float("nan"), u=float("nan"), m=float("nan")):
        self.samples.append((time.time(), t, p, u, m))
        if len(self.samples) > 20000:
            del self.samples[:5000]
        self.max_temp = t if self.max_temp is None else max(self.max_temp, t)

    @property
    def temp(self) -> Optional[float]:
        return self._current_temp()

    def _current_temp(self) -> Optional[float]:
        if self._reader is not None:
            t = self._reader()
            if t is not None:
                self._push(t)
            return t
        if not self.samples:
            return None
        ts, t = self.samples[-1][0], self.samples[-1][1]
        return None if time.time() - ts > self.policy.stale_reading_s else t

    def _emergency(self, why: str):
        t = self._current_temp()
        self.log("[thermal] EMERGENCY STOP: %s" % why)
        set_emergency_latch(why, t, events_path=self.events_path)
        raise ThermalEmergency(why)

    def check(self) -> None:
        p = self.policy
        t = self._current_temp()
        if t is not None and t >= p.emergency_stop_c:
            self._emergency("GPU %.0f C >= emergency_stop_c %.0f C" % (t, p.emergency_stop_c))
        if t is not None and t < p.pause_c:
            return
        # Hot or stale (stale: t is None)
        t0 = time.time()
        first = t
        if self.on_pause_state:
            self.on_pause_state(True)
        log_thermal_event(
            "pause_start",
            first,
            "stale" if first is None else ">= pause_c %.0f" % p.pause_c,
            self.events_path,
        )
        stable_start: Optional[float] = None
        try:
            while True:
                self._sleep(1.0)
                t = self._current_temp()
                if t is not None and t >= p.emergency_stop_c:
                    self._emergency("GPU %.0f C >= emergency_stop_c %.0f C during pause"
                                    % (t, p.emergency_stop_c))
                if t is None:
                    stable_start = None
                    continue
                if t <= p.resume_c:
                    if stable_start is None:
                        stable_start = time.time()
                    elif time.time() - stable_start >= p.resume_stable_s:
                        break
                else:
                    stable_start = None
                if self.on_pause_tick:
                    stable_elapsed = (time.time() - stable_start) if stable_start else 0.0
                    self.on_pause_tick({
                        "temp_c": t,
                        "pause_elapsed_s": round(time.time() - t0, 1),
                        "cooldown_elapsed_s": round(stable_elapsed, 1),
                        "cooldown_required_s": p.resume_stable_s,
                        "resume_c": p.resume_c,
                    })
                if time.time() - t0 >= p.max_pause_s:
                    self._emergency("thermal pause exceeded max_pause_s (%.0fs); preserve checkpoint"
                                    % p.max_pause_s)
        finally:
            if self.on_pause_state:
                self.on_pause_state(False)
        dt = time.time() - t0
        self.pauses += 1
        self.paused_s += dt
        log_thermal_event("resume", t, "paused %.0fs" % dt, self.events_path)
        if self.pauses <= 5 or self.pauses % 50 == 0:
            self.log("  [thermal] pause #%d: %s C >= %.0f -> %s C after %.0fs (total %.0fs)"
                     % (self.pauses, "stale" if first is None else "%.0f" % first,
                        p.pause_c, t, dt, self.paused_s))

    def stats(self) -> dict:
        return {"pauses": self.pauses, "paused_s": round(self.paused_s, 1),
                "max_temp_c": self.max_temp, **{"policy_" + k: v for k, v in self.policy.as_dict().items()}}

    def window(self, t0: float, t1: float):
        return [s for s in self.samples if t0 <= s[0] <= t1]

    def close(self):
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:  # noqa: BLE001
                pass
