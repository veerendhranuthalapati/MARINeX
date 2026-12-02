import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ml.training.retrain_runtime import JobLock, Heartbeat, alive, atomic_json, process_info


def test_retrain_lock_live_and_dead_holder(tmp_path):
    path = tmp_path / "gpu.lock"
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"])
    try:
        lock = JobLock(path, "time.sleep(90)", child.pid).acquire()
        with pytest.raises(SystemExit) as caught:
            JobLock(path, "pytest").acquire()
        assert caught.value.code == 73
        child.terminate(); child.wait(timeout=10)
        replacement = JobLock(path, "pytest").acquire()
        assert json.loads(path.read_text())["pid"] == os.getpid()
        lock.release()  # stale owner cannot release its successor
        assert path.exists()
        replacement.release()
        assert not path.exists()
    finally:
        if child.poll() is None:
            child.terminate(); child.wait(timeout=10)


def test_retrain_background_heartbeat(tmp_path):
    heartbeat = Heartbeat(tmp_path, interval=.05, temperature=False).start()
    try:
        time.sleep(.1)
        first = json.loads((tmp_path / "heartbeat.json").read_text())
        heartbeat.update(phase="val_full", epoch=2, scenes_done=11)
        time.sleep(.15)
        last = json.loads((tmp_path / "heartbeat.json").read_text())
        assert first["timestamp"] != last["timestamp"]
        assert last["phase"] == "val_full" and last["scenes_done"] == 11
    finally:
        heartbeat.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows job-object survival test")
def test_retrain_detached_survives_parent_job_close(tmp_path):
    from ctypes import wintypes as wt
    class Basic(ctypes.Structure):
        _fields_ = [("perprocess", ctypes.c_longlong), ("perjob", ctypes.c_longlong),
                    ("flags", wt.DWORD), ("minws", ctypes.c_size_t), ("maxws", ctypes.c_size_t),
                    ("active", wt.DWORD), ("affinity", ctypes.c_size_t),
                    ("priority", wt.DWORD), ("scheduling", wt.DWORD)]
    class IO(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in ("ro", "wo", "oo", "rt", "wt", "ot")]
    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", IO), ("process_mem", ctypes.c_size_t),
                    ("job_mem", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wt.HANDLE
    k.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    k.CloseHandle.argtypes = [wt.HANDLE]
    job = k.CreateJobObjectW(None, None)
    info = Extended(); info.basic.flags = 0x2000 | 0x800  # KILL_ON_CLOSE | BREAKAWAY_OK
    assert k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    root = Path(__file__).resolve().parents[2]
    spec, pidfile, gate = tmp_path/"spec.json", tmp_path/"child.pid", tmp_path/"go"
    atomic_json(spec, {"command": [sys.executable, "-c", "import time; time.sleep(90)"],
                       "log": str(tmp_path/"child.log"), "pid_file": str(pidfile)})
    script = tmp_path/"parent.ps1"
    script.write_text("while (-not (Test-Path '"+str(gate)+"')) { Start-Sleep -Milliseconds 100 }\n"+
                      "& '"+sys.executable+"' '"+str(root/"scripts/retrain_v2_process.py")+"' spawn --spec '"+str(spec)+"'\n"+
                      "Start-Sleep -Seconds 90\n")
    parent = subprocess.Popen(["powershell.exe", "-NoProfile", "-File", str(script)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    child_pid = None
    try:
        assert k.AssignProcessToJobObject(job, int(parent._handle)), ctypes.get_last_error()
        gate.write_text("go")
        deadline = time.time()+25
        while not pidfile.exists() and time.time() < deadline:
            time.sleep(.1)
        assert pidfile.exists(), "detached child failed to launch"
        child_pid = int(pidfile.read_text())
        assert alive(child_pid)
        k.CloseHandle(job); job = None  # kills parent shell and non-breakaway descendants
        parent.wait(timeout=10)
        assert alive(child_pid), "child died with parent job object"
    finally:
        if job: k.CloseHandle(job)
        if parent.poll() is None: parent.terminate(); parent.wait(timeout=10)
        if child_pid and alive(child_pid):
            subprocess.run(["taskkill", "/PID", str(child_pid), "/F"], capture_output=True)
