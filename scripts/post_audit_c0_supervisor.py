"""C0 supervisor: 600s pre-cool, one --new start (attempt 3), monitor only (no auto-resume)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.training.post_audit_budget import record_open_training_session
from ml.training.post_audit_c0_attempts import (
    MAX_ATTEMPTS,
    attempts_remaining,
    reserve_attempt,
    update_attempt,
    load_registry,
    load_single_retry_auth,
    record_attempt,
)
from ml.training.c0_thermal_qualification import qualify_after_stable_cool
from ml.training.post_audit_campaign import (
    PREFLIGHT_PATH,
    RUN_ROOT,
    STATE_PATH,
    LaunchRequest,
    c0_train_argv,
    sha256_file,
    validate_launch,
    validate_preflight_document,
)
from ml.training.retrain_runtime import JobLock, alive, atomic_json, detached, keep_awake, process_info, utcnow
from ml.utils.gpu_safety import THERMAL_EXIT_CODE, ThermalEmergency, load_policy, read_gpu_temp_once, wait_temp_stable

DEFAULT_C0_RUN_ID = "2026-12-02_control_pw_auto_seed42"
GPU_LOCK = ROOT / "experiments/real_s1/.retrain_v2_gpu.lock"
HOLD = ROOT / "experiments/real_s1/HOLD_BEFORE_R2"
VENV = ROOT / ".venv312/Scripts/python.exe"


def log_line(path: Path, msg: str) -> None:
    line = "%s %s\n" % (utcnow(), msg)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(line.strip(), flush=True)


def fresh_new_argv() -> list:
    dr = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    hn = dr / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    argv = c0_train_argv(ROOT, hn)
    argv[0] = str(VENV if VENV.is_file() else ROOT / ".venv/Scripts/python.exe")
    return argv


def spawn_trainer(run_dir: Path, attempt: int, cmd: list):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "logs" / ("attempt_%d_train.log" % attempt)
    env = os.environ.copy()
    env.setdefault("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))
    env["MARINEX_C0_ATTEMPT"] = str(attempt)
    env["MARINEX_C0_SUPERVISOR"] = str(os.getpid())
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    proc = detached(cmd, log_path, cwd=str(ROOT), env=env)
    (run_dir / ("attempt_%d.pid" % attempt)).write_text(str(proc.pid), encoding="ascii")
    if attempt == 1 and (run_dir / "attempt_1.spawn.json").is_file():
        pass
    else:
        atomic_json(
            run_dir / ("attempt_%d.spawn.json" % attempt),
            {"command": cmd, "utc": utcnow(), "pid": proc.pid, "mode": "new"},
        )
    return proc


def verify_trainer(pid: int, run_id: str) -> bool:
    info = process_info(pid)
    if not info:
        return False
    cmd = str(info.get("command") or "")
    return run_id in cmd and "real_s1_train.py" in cmd.lower()


def trainer_pid_from_lock(run_id: str) -> int:
    if not GPU_LOCK.is_file():
        return 0
    try:
        lock = json.loads(GPU_LOCK.read_text(encoding="utf-8"))
        pid = int(lock.get("pid") or 0)
        return pid if pid and alive(pid) and verify_trainer(pid, run_id) else 0
    except (json.JSONDecodeError, ValueError, TypeError):
        return 0


def _tail_gpu_health(run_dir: Path) -> dict:
    path = run_dir / "logs/gpu_health.jsonl"
    if not path.is_file():
        return {}
    last = ""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                last = line.strip()
    return json.loads(last) if last else {}


def lifecycle(run_dir: Path, trainer_pid: int) -> str:
    th = {}
    tp = run_dir / "logs/thermal_state.json"
    if tp.is_file():
        try:
            th = json.loads(tp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    gh = _tail_gpu_health(run_dir)
    if trainer_pid and alive(trainer_pid):
        if th.get("paused") or gh.get("stage") == "thermal_pause":
            return "COOLING"
        return "TRAINING"
    if th.get("paused"):
        return "COOLING"
    return "IDLE"


def gates_ready(run_dir: Path, *, final_attempt: bool) -> tuple[bool, list]:
    reasons: list = []
    if shutil.disk_usage(ROOT).free < 15 * 1024 ** 3:
        reasons.append("less than 15 GiB free disk before launch")
    if (run_dir / "STOP").is_file() or (run_dir / "STOP_QUEUE").is_file():
        reasons.append("STOP present")
    if not HOLD.is_file():
        reasons.append("HOLD_BEFORE_R2 missing")
    pf_path = ROOT / PREFLIGHT_PATH
    if not pf_path.is_file():
        reasons.append("preflight_results.json missing")
        return (False, reasons)
    pf = json.loads(pf_path.read_text(encoding="utf-8"))
    reasons.extend(validate_preflight_document(pf, ROOT))
    req = LaunchRequest(DEFAULT_C0_RUN_ID, RUN_ROOT, "C0")
    verdict = validate_launch(req, repo_root=ROOT)
    if not verdict.allowed:
        reasons.extend(verdict.reasons)
    lh = pf.get("launch_hashes") or {}
    pairs = (
        ("train_entry_sha256", "scripts/real_s1_train.py"),
        ("campaign_module_sha256", "ml/training/post_audit_campaign.py"),
        ("controller_sha256", "scripts/post_audit_campaign_controller.py"),
    )
    for key, rel in pairs:
        want = lh.get(key)
        if want and sha256_file(ROOT / rel).lower() != str(want).lower():
            reasons.append("%s hash mismatch at spawn" % key)
    return (not reasons, reasons)


def wait_prelaunch_cool(run_dir: Path, sup_log: Path) -> float:
    pol = load_policy()
    ev = run_dir / "logs/thermal_events.jsonl"
    ev.parent.mkdir(parents=True, exist_ok=True)

    def abort_check():
        if (run_dir / "STOP").is_file() or (run_dir / "STOP_QUEUE").is_file():
            return "STOP present during cooling"
        return None

    log_line(sup_log, "pre-launch cool: <=%.0fC for %.0fs" % (pol.resume_c, pol.launch_stable_s))
    return wait_temp_stable(
        pol,
        events_path=ev,
        log=lambda m: log_line(sup_log, m),
        abort_check=abort_check,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_C0_RUN_ID)
    ap.add_argument("--poll-sec", type=float, default=30.0)
    ap.add_argument("--clean-new", action="store_true", help="authorized attempt 3 (--new only)")
    args = ap.parse_args()
    if args.run_id != DEFAULT_C0_RUN_ID:
        raise SystemExit("This supervisor is restricted to the approved C0 run")

    reg = load_registry(ROOT)
    if args.clean_new and attempts_remaining(ROOT) <= 0:
        print("C0 attempt budget consumed", flush=True)
        return 77

    run_dir = ROOT / RUN_ROOT / args.run_id
    sup_lock = ROOT / "experiments/real_s1/.post_audit_c0_supervisor.lock"
    with JobLock(sup_lock, "post_audit_c0_supervisor"):
        keep_awake(True)
        sup_log = run_dir / "supervisor.log"
        sup_state = run_dir / "supervisor_state.json"
        (run_dir / "supervisor.pid").write_text(str(os.getpid()), encoding="ascii")
        watch = 0
        child = None
        attempt_n = None
        try:
            final = args.clean_new and attempts_remaining(ROOT) >= 1
            ready, reasons = gates_ready(run_dir, final_attempt=final)
            if not ready:
                atomic_json(sup_state, {"lifecycle": "BLOCKED", "reasons": reasons, "utc": utcnow()})
                return 72

            watch = trainer_pid_from_lock(args.run_id)
            if args.clean_new and not watch:
                final_temp = wait_prelaunch_cool(run_dir, sup_log)
                pol = load_policy()
                auth_doc = load_single_retry_auth(ROOT)
                auth_note = json.dumps(auth_doc or {"note": "supervised clean retry"})
                train_sha = sha256_file(ROOT / "scripts/real_s1_train.py")
                attempt_n = len(reg.get("attempts") or []) + 1
                qualify_after_stable_cool(
                    ROOT,
                    run_dir,
                    attempt_n=attempt_n,
                    supervisor_pid=os.getpid(),
                    stable_seconds=pol.launch_stable_s,
                    final_temp_c=final_temp,
                    authorization=auth_note,
                    train_entry_sha256=train_sha,
                )
                log_line(sup_log, "thermal qualification written; latch archived if present")
                ready, reasons = gates_ready(run_dir, final_attempt=final)
                if not ready:
                    atomic_json(sup_state, {"lifecycle": "BLOCKED", "reasons": reasons, "utc": utcnow()})
                    return 72
                cmd = fresh_new_argv()
                attempt_n = reserve_attempt(ROOT, command=cmd)
                log_line(sup_log, "attempt_%d clean --new (authorized retry)" % attempt_n)
                child = spawn_trainer(run_dir, attempt_n, cmd)
                watch = child.pid
                update_attempt(ROOT, attempt_n, outcome="started", wrapper_pid=watch,
                               mode="clean_new", spawned_utc=utcnow())
                record_open_training_session(
                    ROOT, start_utc=utcnow(), command=" ".join(cmd[:8]), run_id=args.run_id
                )
            elif watch:
                log_line(sup_log, "monitor trainer pid=%s" % watch)
            else:
                log_line(sup_log, "no trainer; auto-restart disabled")

            while True:
                if child is not None and child.poll() is not None:
                    rc = child.returncode
                    done = rc == 0 and (run_dir / "DONE").is_file()
                    life = "DONE" if done else "STOPPED" if (run_dir / "STOP").is_file() else "FAILED"
                    update_attempt(ROOT, attempt_n, outcome=life.lower(), exit_code=rc)
                    final_state = {"lifecycle": life, "phase": "C0_" + life,
                                   "run_id": args.run_id, "trainer_alive": False,
                                   "exit_code": rc, "auto_restart_disabled": True, "utc": utcnow()}
                    atomic_json(sup_state, final_state)
                    atomic_json(ROOT / STATE_PATH, final_state)
                    log_line(sup_log, "trainer ended exit=%s; no automatic restart" % rc)
                    return rc if rc else (0 if done else 1)
                watch = trainer_pid_from_lock(args.run_id) or watch
                if watch and not alive(watch):
                    watch = 0
                life = lifecycle(run_dir, watch)
                gh = _tail_gpu_health(run_dir)
                atomic_json(
                    sup_state,
                    {
                        "lifecycle": life,
                        "supervisor_pid": os.getpid(),
                        "trainer_pid": watch,
                        "trainer_alive": bool(watch and alive(watch)),
                        "gpu_temp_c": read_gpu_temp_once(),
                        "global_step": gh.get("global_step"),
                        "auto_restart_disabled": load_registry(ROOT).get("auto_restart_disabled"),
                        "utc": utcnow(),
                    },
                )
                atomic_json(
                    ROOT / STATE_PATH,
                    {
                        "phase": "C0_TRAINING" if life == "TRAINING" else "C0_COOLING" if life == "COOLING" else "C0_IDLE",
                        "run_id": args.run_id,
                        "trainer_pid": watch,
                        "supervisor_pid": os.getpid(),
                        "lifecycle": life,
                        "utc": utcnow(),
                    },
                )
                if (run_dir / "STOP_QUEUE").is_file() and not (run_dir / "STOP").exists():
                    (run_dir / "STOP").write_text("STOP_QUEUE requested; stopping sole C0 child", encoding="utf-8")
                if (run_dir / "STOP").is_file() and not watch:
                    return 85
                if watch and alive(watch):
                    if (run_dir / "DONE").is_file():
                        return 0
                    time.sleep(args.poll_sec)
                    continue
                log_line(sup_log, "no live trainer; auto-restart disabled")
                return 1
        except ThermalEmergency as exc:
            log_line(sup_log, "thermal block: %s" % exc)
            atomic_json(sup_state, {"lifecycle": "BLOCKED", "reason": str(exc), "utc": utcnow()})
            return int(THERMAL_EXIT_CODE)
        except SystemExit as exc:
            if str(exc):
                log_line(sup_log, "abort: %s" % exc)
            return 85 if "STOP" in str(exc) else 1
        except Exception as exc:
            if attempt_n is not None and child is None:
                update_attempt(ROOT, attempt_n, outcome="spawn_failed", error=repr(exc))
            atomic_json(sup_state, {"lifecycle": "FAILED", "reason": repr(exc), "utc": utcnow()})
            raise
        finally:
            keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
