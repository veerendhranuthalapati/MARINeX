"""Windows-safe campaign process ownership, detached launch and heartbeat."""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

LOCK_BUSY = 73


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def process_info(pid):
    if os.name == "nt":
        cmd = ("$p=Get-CimInstance Win32_Process -Filter 'ProcessId=" + str(int(pid)) +
               "'; if($p){@{pid=$p.ProcessId; start=$p.CreationDate.ToUniversalTime().ToString('o'); "
               "command=$p.CommandLine; parent=$p.ParentProcessId}|ConvertTo-Json -Compress}")
        result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd],
                                capture_output=True, text=True, timeout=20,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise RuntimeError("Cannot verify process ownership: " + result.stderr)
        return json.loads(result.stdout) if result.stdout.strip() else None
    try:
        command = Path(f"/proc/{pid}/cmdline").read_text().replace("\0", " ")
        return {"pid": pid, "command": command,
                "start": Path(f"/proc/{pid}/stat").read_text().split()[21]}
    except FileNotFoundError:
        return None


def alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5  # fail closed on access denied
        code = ctypes.c_ulong()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False


@contextlib.contextmanager
def _guard(path):
    path = Path(str(path) + ".guard")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        if not path.stat().st_size:
            fh.write(b"0"); fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fh.seek(0)
            if os.name == "nt":
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh, fcntl.LOCK_UN)


class JobLock:
    def __init__(self, path, job, pid=None):
        self.path, self.job, self.pid = Path(path), job, int(pid or os.getpid())
        self.token = uuid.uuid4().hex

    def acquire(self):
        with _guard(self.path):
            if self.path.exists():
                old = json.loads(self.path.read_text(encoding="utf-8"))
                info = process_info(old["pid"])
                if info and info["start"] == old["start"]:
                    if old["job"].lower() in (info["command"] or "").lower():
                        raise SystemExit(LOCK_BUSY)
                    # A live owner whose command cannot be inspected is not safely stale.
                    raise RuntimeError("Lock owner is alive; command mismatch requires inspection")
            info = process_info(self.pid)
            if not info or self.job.lower() not in (info["command"] or "").lower():
                raise ValueError("job must identify the live owner's command line")
            atomic_json(self.path, {**info, "job": self.job, "token": self.token, "acquired": utcnow()})
        return self

    def release(self):
        with _guard(self.path):
            if self.path.exists():
                old = json.loads(self.path.read_text(encoding="utf-8"))
                if old.get("token") == self.token:
                    self.path.unlink()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()


def detached(command, log, *, cwd=None, env=None):
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP |
                                   subprocess.CREATE_BREAKAWAY_FROM_JOB)
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        kwargs["startupinfo"] = startup
    else:
        kwargs["start_new_session"] = True
    with Path(log).open("a", encoding="utf-8") as fh:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                cwd=cwd, env=env, close_fds=True, **kwargs)


class Heartbeat:
    def __init__(self, directory, phase="train", interval=15., telemetry=None, temperature=True):
        self.path = Path(directory) / "heartbeat.json"
        self.state = dict(pid=os.getpid(), phase=phase, epoch=0, step=0, scenes_done=0, gpu_temp_c=None)
        self.interval, self.telemetry, self.temperature = interval, telemetry, temperature
        self._mutex, self._stop = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="campaign-heartbeat")

    def update(self, **values):
        with self._mutex:
            self.state.update(values)

    def _run(self):
        while not self._stop.is_set():
            try:
                with self._mutex:
                    record = dict(self.state)
                if self.telemetry:
                    snap = self.telemetry.snapshot()
                    record.update(epoch=snap.get("epoch", record["epoch"]),
                                  step=snap.get("global_step", record["step"]),
                                  gpu_temp_c=snap.get("gpu_temp"))
                elif self.temperature:
                    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=8,
                                       **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
                    if q.returncode == 0:
                        record["gpu_temp_c"] = float(q.stdout.splitlines()[0])
                record["timestamp"] = utcnow()
                atomic_json(self.path, record)
            except Exception as exc:
                print("heartbeat write failed:", repr(exc), flush=True)
            self._stop.wait(self.interval)

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self._stop.set()
        self.thread.join(timeout=10)


def keep_awake(enable=True):
    if os.name == "nt":
        result = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if enable else 0x80000000)
        if not result:
            raise OSError("SetThreadExecutionState failed")
