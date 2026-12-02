"""Monitor retrain v2 campaign jobs; auto-fix safe failures; wake agent on action needed."""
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
RUNS = ROOT / "experiments" / "real_s1"
VENV = ROOT / ".venv312" / "Scripts" / "python.exe"
if not VENV.is_file():
    VENV = ROOT / ".venv" / "Scripts" / "python.exe"
EVAL = ROOT / "scripts" / "retrain_eval.py"
START_DASH = ROOT / "scripts" / "start_retrain_v2_dashboard.ps1"
WAKE_SENTINEL = "AGENT_LOOP_WAKE_RETRAIN_V2"
PLAN = tuple("v2_R%s" % x for x in ("0", "1", "2", "3", "4", "5"))


def data_root() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def rv2() -> Path:
    d = data_root() / "_retrain_v2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == 259
    finally:
        k32.CloseHandle(h)


def read_pid(path: Path) -> int:
    try:
        return int(path.read_text(encoding="ascii", errors="ignore").strip() or 0)
    except (OSError, ValueError):
        return 0


def log_tail(path: Path, n: int = 30) -> str:
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


def parse_gate_log(path: Path) -> dict:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    obj = None
    i = 0
    while True:
        start = text.find("{", i)
        if start < 0:
            break
        depth, end = 0, start
        for j, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end <= start:
            break
        try:
            parsed = json.loads(text[start:end])
            if isinstance(parsed, dict) and parsed.get("a2") is not None:
                obj = parsed
        except json.JSONDecodeError:
            pass
        i = end
    return obj or {}


def append_alert(dr: Path, code: str, message: str, detail: dict | None = None) -> dict:
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "code": code,
        "message": message,
        "detail": detail or {},
    }
    with (dr / "alerts.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def should_wake(dr: Path, rec: dict) -> bool:
    ack = dr / "agent_ack.json"
    last = ""
    if ack.is_file():
        try:
            last = json.loads(ack.read_text(encoding="utf-8")).get("last_ts", "")
        except json.JSONDecodeError:
            pass
    return rec["ts"] > last


def restart_dashboard(dr: Path) -> str:
    if not START_DASH.is_file():
        return "missing start script"
    subprocess.run(
        ["powershell", "-NoProfile", "-File", str(START_DASH)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return "dashboard_restart"


def restart_sanity(dr: Path) -> str:
    log = dr / "sanity_gate.log"
    pidf = dr / "sanity_gate.pid"
    cmd = [str(VENV), "-u", str(EVAL), "--sanity-gate"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n--- watchdog re-run %s ---\n" % datetime.now(timezone.utc).isoformat())
    p = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=open(log, "a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0x00000008),
    )
    pidf.write_text(str(p.pid), encoding="utf-8")
    return "sanity_restart pid=%s" % p.pid


def collect_issues(dr: Path) -> list[dict]:
    issues = []
    dash_pid = read_pid(dr / "dashboard.pid")
    if not pid_alive(dash_pid):
        issues.append({"code": "DASHBOARD_DOWN", "pid": dash_pid})

    gate = parse_gate_log(dr / "sanity_gate.log")
    a2 = gate.get("a2") if isinstance(gate.get("a2"), dict) else {}
    sanity_pid = read_pid(dr / "sanity_gate.pid")
    sanity_alive = pid_alive(sanity_pid)
    eval_ok = (dr / "v2_ref_a2" / "eval_v2.json").is_file()
    tail = log_tail(dr / "sanity_gate.log", 5)

    if sanity_alive:
        issues.append({"code": "SANITY_RUNNING", "pid": sanity_pid})
    elif not eval_ok and sanity_pid and not sanity_alive:
        issues.append({"code": "SANITY_DIED", "pid": sanity_pid, "tail": tail})
    elif a2.get("pass") is True:
        issues.append({"code": "GATE_PASSED", "gate": a2})
    elif a2.get("pass") is False or "sanity gate FAILED" in tail:
        issues.append({"code": "GATE_FAILED", "gate": a2})
    elif eval_ok:
        issues.append({"code": "GATE_PASSED", "gate": a2})

    for rid in PLAN:
        exp = RUNS / rid
        if not (exp / "config.yaml").is_file():
            continue
        tp = read_pid(exp / "logs" / "train.pid")
        sup = read_pid(ROOT / "experiments" / "real_s1" / ("%s_supervisor.pid" % rid))
        if tp and not pid_alive(tp):
            issues.append({"code": "TRAIN_CRASHED", "experiment": rid, "pid": tp})
        if sup and not pid_alive(sup) and (exp / "checkpoints" / "checkpoint_last.pt").is_file():
            hist = exp / "history.csv"
            if hist.is_file():
                issues.append({"code": "SUPERVISOR_DOWN", "experiment": rid, "pid": sup})

    return issues


def auto_fix(dr: Path, issues: list[dict]) -> list[str]:
    actions = []
    codes = {i["code"] for i in issues}
    if "DASHBOARD_DOWN" in codes:
        actions.append(restart_dashboard(dr))
    if "GATE_FAILED" in codes and "SANITY_RUNNING" not in codes:
        ev_path = dr / "v2_ref_a2" / "eval_v2.json"
        stale = True
        if ev_path.is_file():
            try:
                ev = json.loads(ev_path.read_text(encoding="utf-8"))
                stale = "global_at_report_thr" not in (ev.get("M1") or {})
            except json.JSONDecodeError:
                pass
        if stale:
            actions.append(restart_sanity(dr))
    if "SANITY_DIED" in codes and "SANITY_RUNNING" not in codes:
        actions.append(restart_sanity(dr))
    return actions


def agent_prompt(issues: list[dict], actions: list[str]) -> str:
    codes = ", ".join(i["code"] for i in issues)
    return (
        "Retrain v2 watchdog alert (%s). Read marinex_data/_retrain_v2/alerts.jsonl (latest), "
        "fix root cause, resume campaign (retrain_campaign / training). Auto-fix tried: %s"
        % (codes, actions or "none")
    )


def run_once(do_auto_fix: bool, ping_agent: bool) -> int:
    dr = rv2()
    issues = collect_issues(dr)
    actionable = [i for i in issues if i["code"] not in ("GATE_PASSED", "SANITY_RUNNING")]
    actions = auto_fix(dr, issues) if do_auto_fix else []

    state = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "issues": issues,
        "auto_fix_actions": actions,
    }
    (dr / "watchdog_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    wake = None
    if actionable:
        rec = append_alert(
            dr,
            actionable[0]["code"],
            "watchdog detected: " + ", ".join(i["code"] for i in actionable),
            {"issues": issues, "actions": actions},
        )
        if ping_agent and should_wake(dr, rec):
            wake = {
                "sentinel": WAKE_SENTINEL,
                "prompt": agent_prompt(actionable, actions),
                "alert": rec,
            }
            (dr / "agent_wake.json").write_text(json.dumps(wake, indent=2), encoding="utf-8")
            print("%s %s" % (WAKE_SENTINEL, json.dumps(wake)), flush=True)

    if not actionable:
        print("ok", flush=True)
    return 0 if not actionable or actionable[0]["code"] == "GATE_PASSED" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto-fix", action="store_true", help="restart dashboard / re-run sanity when safe")
    ap.add_argument("--ping-agent", action="store_true", help="emit AGENT_LOOP_WAKE on new alerts")
    ap.add_argument("--loop", type=int, default=0, help="repeat every N seconds (0 = once)")
    ap.add_argument("--campaign-safe", action="store_true", help="lock-aware serial queue monitoring; never start an evaluator alongside training")
    args = ap.parse_args()
    if args.campaign_safe:
        sys.path.insert(0,str(ROOT))
        from ml.training.retrain_campaign_control import watchdog_loop
        return watchdog_loop(args.loop or 60)
    if args.loop > 0:
        while True:
            run_once(args.auto_fix, args.ping_agent)
            time.sleep(args.loop)
    return run_once(args.auto_fix, args.ping_agent)


if __name__ == "__main__":
    raise SystemExit(main())
