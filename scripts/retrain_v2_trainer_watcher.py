"""Minimal detached watcher for one live real_s1_train PID (campaign v2)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.training.retrain_runtime import JobLock, alive, atomic_json, detached, keep_awake, utcnow

RUNS = ROOT / "experiments" / "real_s1"


def log_line(path: Path, message: str) -> None:
    line = "%s %s\n" % (utcnow(), message)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(line.strip(), flush=True)


def latest_spawn_command(exp_dir: Path, intentional_reload: bool = False) -> list:
    specs = sorted(exp_dir.glob("attempt_*.spawn.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not specs:
        raise FileNotFoundError("no attempt_*.spawn.json under %s" % exp_dir)
    spec = json.loads(specs[0].read_text(encoding="utf-8-sig"))
    cmd = list(spec["command"])
    if "--resume" not in cmd:
        cmd += ["--resume", "--require-resume"]
    patch_path = exp_dir / "reload_spawn_patch.json"
    if intentional_reload and patch_path.exists():
        patch = json.loads(patch_path.read_text(encoding="utf-8-sig"))
        extra = list(patch.get("append") or [])
        for i in range(0, len(extra), 2):
            flag = extra[i]
            if flag in cmd:
                continue
            cmd.extend(extra[i : i + 2])
    return cmd


def spawn_trainer(exp_dir: Path, attempt_n: int, log_path: Path, intentional_reload: bool = False) -> int:
    cmd = latest_spawn_command(exp_dir, intentional_reload=intentional_reload)
    pid_file = exp_dir / ("attempt_%d.pid" % attempt_n)
    attempt_log = exp_dir / ("attempt_%d.log" % attempt_n)
    proc = detached(cmd, attempt_log, cwd=str(ROOT))
    pid_file.write_text(str(proc.pid), encoding="ascii")
    return proc.pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch-pid", type=int, required=True)
    ap.add_argument("--experiment", default="v2_R1")
    ap.add_argument("--poll-sec", type=float, default=30.0)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--backoff-sec", type=int, default=120)
    args = ap.parse_args()
    exp_dir = RUNS / args.experiment
    log_path = exp_dir / "trainer_watcher.log"
    lock_path = RUNS / (".retrain_v2_trainer_watcher_%s.lock" % args.experiment)
    with JobLock(lock_path, args.experiment):
        keep_awake(True)
        try:
            watch = int(args.watch_pid)
            attempts_used = 0
            log_line(log_path, "watcher start pid=%s watch_pid=%s poll=%ss" % (os.getpid(), watch, args.poll_sec))
            while True:
                if alive(watch):
                    time.sleep(args.poll_sec)
                    continue
                if (exp_dir / "DONE").exists():
                    log_line(log_path, "trainer %s exited; DONE present — exit 0" % watch)
                    return 0
                if (exp_dir / "STOP").exists():
                    log_line(log_path, "trainer %s exited; STOP present — exit 85" % watch)
                    return 85
                reload_flag = exp_dir / "INTENTIONAL_RELOAD"
                intentional = reload_flag.exists()
                exit_code = None
                try:
                    import ctypes
                    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                    h = kernel.OpenProcess(0x1000, False, int(watch))
                    if h:
                        code = ctypes.c_ulong()
                        if kernel.GetExitCodeProcess(h, ctypes.byref(code)):
                            exit_code = int(code.value)
                        kernel.CloseHandle(h)
                except Exception:
                    pass
                if intentional or exit_code == 88:
                    if reload_flag.exists():
                        reload_flag.unlink()
                    log_line(log_path, "intentional reload after trainer %s (exit=%s); resuming"
                               % (watch, exit_code))
                    watch = spawn_trainer(
                        exp_dir, len(list(exp_dir.glob("attempt_*.pid"))) + 1, log_path,
                        intentional_reload=True)
                    log_line(log_path, "intentional reload spawned trainer_pid=%s" % watch)
                    continue
                if attempts_used >= args.max_attempts:
                    log_line(log_path, "trainer %s exited; max %d resume attempts — exit 1" % (watch, args.max_attempts))
                    return 1
                gpu_lock = RUNS / ".retrain_v2_gpu.lock"
                if gpu_lock.exists():
                    owner = json.loads(gpu_lock.read_text(encoding="utf-8-sig"))
                    opid = int(owner.get("pid") or 0)
                    if alive(opid) and opid != watch:
                        log_line(log_path, "trainer died but gpu lock held by pid=%s — wait" % opid)
                        time.sleep(args.poll_sec)
                        continue
                    if not alive(opid):
                        try:
                            gpu_lock.unlink()
                            log_line(log_path, "cleared stale gpu lock pid=%s" % opid)
                        except OSError:
                            pass
                if attempts_used > 0:
                    log_line(log_path, "backoff %ss before resume attempt %d" % (args.backoff_sec, attempts_used + 1))
                    time.sleep(args.backoff_sec)
                attempts_used += 1
                attempt_n = len(list(exp_dir.glob("attempt_*.pid"))) + 1
                watch = spawn_trainer(exp_dir, attempt_n, log_path)
                log_line(log_path, "resume attempt %d/%d spawned trainer_pid=%s" % (attempts_used, args.max_attempts, watch))
        finally:
            keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())