"""
Phase 0.9 thermal supervisor — one training child; auto-recover after emergency latch.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42"
SUP_PID = EXP_DIR / "supervisor.pid"
SUP_STATE = EXP_DIR / "supervisor_state.json"
TRAIN_SCRIPT = ROOT / "scripts" / "ml_v2_phase09_sos_baseline_train.py"


def _write_state(body: dict) -> None:
    body["updated_at"] = datetime.now(timezone.utc).isoformat()
    body["supervisor_pid"] = os.getpid()
    SUP_STATE.write_text(json.dumps(body, indent=2), encoding="utf-8")


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _training_done() -> bool:
    res = _read_json(EXP_DIR / "training_result.json")
    if not isinstance(res, dict):
        return False
    reason = str(res.get("stop_reason", ""))
    if res.get("status") == "completed" and not reason.startswith("thermal_emergency"):
        if "early_stopping" in reason or "max_epochs" in reason:
            return True
    return False


def _other_trainers() -> list[int]:
    out: list[int] = []
    try:
        ps = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "Where-Object { $_.CommandLine -match 'ml_v2_phase09_sos_baseline_train.py' } | "
                "Select-Object -ExpandProperty ProcessId",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        for line in ps.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                out.append(int(line))
    except Exception:  # noqa: BLE001
        pass
    return out


def _spawn_child(resume: bool) -> subprocess.Popen:
    py = sys.executable
    cmd = [py, str(TRAIN_SCRIPT)]
    if resume:
        cmd.append("--resume")
    cmd.extend(["--skip-cuda-smoke", "--skip-launch-wait"])
    env = os.environ.copy()
    if "MARINEX_DATA_ROOT" not in env:
        env["MARINEX_DATA_ROOT"] = str(Path.home() / "marinex_data")
    return subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _recover_from_latch(pol, events_path: Path, note: str) -> bool:
    from ml.utils.gpu_safety import clear_emergency_latch, is_emergency_latched, read_emergency_latch, wait_temp_stable

    if not is_emergency_latched():
        return False
    lat = read_emergency_latch()
    cd = pol.supervisor_latch_cooldown_s
    _write_state({
        "state": "WAITING_LATCH_COOLDOWN",
        "latch": lat,
        "cooldown_required_s": cd,
        "child_pid": None,
    })
    print("[supervisor] emergency latch — waiting %.0fs <= %.0fC before auto-resume" % (cd, pol.resume_c))
    try:
        wait_temp_stable(pol, duration_s=cd, events_path=events_path)
    except Exception as exc:  # noqa: BLE001
        print("[supervisor] latch cooldown failed:", exc)
        return False
    clear_emergency_latch(manual_authorization=note)
    _write_state({"state": "LATCH_CLEARED", "child_pid": None})
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Resume from checkpoint_last.pt")
    ap.add_argument(
        "--authorize-emergency-clear",
        metavar="NOTE",
        help="Skip 5-minute wait and clear latch immediately",
    )
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from ml.utils.gpu_safety import THERMAL_EXIT_CODE, clear_emergency_latch, is_emergency_latched, load_policy

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    SUP_PID.write_text(str(os.getpid()), encoding="ascii")
    pol = load_policy()
    events_path = EXP_DIR / "thermal_events.jsonl"
    latch_emergencies = 0

    if is_emergency_latched() and args.authorize_emergency_clear:
        clear_emergency_latch(manual_authorization=args.authorize_emergency_clear)
    elif is_emergency_latched():
        if not _recover_from_latch(pol, events_path, "supervisor auto: 5min post-latch cooldown"):
            return THERMAL_EXIT_CODE

    if _training_done():
        _write_state({"state": "COMPLETED", "child_pid": None})
        print("Training already completed.")
        return 0

    existing = _other_trainers()
    if existing:
        _write_state({"state": "CHILD_ALREADY_RUNNING", "child_pids": existing})
        print("ABORT: training child already running:", existing)
        return 1

    restarts = 0
    max_restarts = 48
    child: subprocess.Popen | None = None
    try:
        while restarts < max_restarts:
            if _training_done():
                _write_state({"state": "COMPLETED", "child_pid": None, "restarts": restarts})
                return 0

            child = _spawn_child(resume=args.resume or restarts > 0)
            _write_state({
                "state": "RUNNING_CHILD",
                "child_pid": child.pid,
                "restarts": restarts,
            })
            code = child.wait()
            child = None

            res = _read_json(EXP_DIR / "training_result.json") or {}

            if is_emergency_latched():
                latch_emergencies += 1
                _write_state({
                    "state": "EMERGENCY_STOP",
                    "child_exit_code": code,
                    "training_result": res.get("stop_reason"),
                    "restarts": restarts,
                    "latch_emergencies": latch_emergencies,
                })
                if latch_emergencies > pol.supervisor_max_emergency_stops:
                    print("ABORT: too many emergency stops")
                    return THERMAL_EXIT_CODE
                if _recover_from_latch(
                    pol,
                    events_path,
                    "supervisor auto-restart after emergency (5min cooldown)",
                ):
                    restarts += 1
                    args.resume = True
                    continue
                return THERMAL_EXIT_CODE

            if _training_done():
                _write_state({"state": "COMPLETED", "child_exit_code": code, "restarts": restarts})
                return 0

            if code == 0 and res.get("status") != "thermal_stopped":
                return 0

            restarts += 1
            _write_state({
                "state": "CHILD_EXIT_RECOVER",
                "child_exit_code": code,
                "restarts": restarts,
                "detail": res.get("stop_reason"),
            })
            time.sleep(5)

    finally:
        if child is not None and child.poll() is None:
            child.terminate()
        try:
            SUP_PID.unlink(missing_ok=True)
        except OSError:
            pass

    _write_state({"state": "MAX_RESTARTS", "restarts": restarts})
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
