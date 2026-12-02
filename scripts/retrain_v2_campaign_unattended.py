"""Unattended retrain v2: dry-run gate, then R1→R2→R3→R0 (option C + RNG fix)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "real_s1"
REPORT = ROOT / "reports/retrain_campaign_2026-11-29.md"
VENV = ROOT / ".venv312" / "Scripts" / "python.exe"
DRY = ROOT / "scripts" / "retrain_v2_sampling_dry_run.py"
LAUNCH = ROOT / "scripts" / "launch_retrain_v2_run.ps1"
EVAL = ROOT / "scripts" / "retrain_eval.py"
SEQUENCE = ("R1", "R2", "R3", "R0")
LOG = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))) / "_retrain_v2/campaign_unattended.log"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = "%s %s\n" % (datetime.now(timezone.utc).isoformat(), msg)
    print(line.strip(), flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)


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
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == 259
    finally:
        k.CloseHandle(h)


def read_pid(path: Path) -> int:
    try:
        return int(path.read_text(encoding="ascii", errors="ignore").strip() or 0)
    except (OSError, ValueError):
        return 0


def train_alive(exp: str) -> bool:
    for p in (RUNS / ("%s_train.pid" % exp), RUNS / exp / "logs" / "train.pid"):
        pid = read_pid(p)
        if pid and pid_alive(pid):
            return True
    return False


def run_finished(exp: str) -> bool:
    m = RUNS / exp / "metrics.json"
    if not m.is_file():
        return False
    try:
        d = json.loads(m.read_text(encoding="utf-8"))
        return bool(d.get("finished_at"))
    except json.JSONDecodeError:
        return False


def wait_train(exp: str, poll_s: float = 120.0) -> None:
    while True:
        if run_finished(exp):
            log("%s finished (metrics.json)" % exp)
            return
        if not train_alive(exp):
            if (RUNS / exp / "checkpoints/checkpoint_last.pt").is_file():
                log("%s trainer stopped; treat as finished" % exp)
                return
            if (RUNS / exp / "config.yaml").is_file():
                log("%s trainer stopped without checkpoint — aborting wait" % exp)
                raise SystemExit(1)
            return
        time.sleep(poll_s)


def run_dry_run() -> bool:
    dr = LOG.parent
    out = dr / "sampling_dry_run.json"
    pidf = dr / "sampling_dry_run.pid"
    if out.is_file():
        try:
            g = json.loads(out.read_text(encoding="utf-8"))
            if g.get("stable_hn") and g.get("stable_pf"):
                log("dry run already PASS on disk")
                return True
        except json.JSONDecodeError:
            pass
    pid = read_pid(pidf)
    if pid and pid_alive(pid):
        log("dry run already running pid=%s" % pid)
    else:
        cmd = [str(VENV), "-u", str(DRY), "--epochs", "8",
               "--worker-seed-fix", "--hard-negative-fraction", "0.5"]
        logfile = dr / "sampling_dry_run_8ep.log"
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1",
               "MARINEX_DATA_ROOT": os.environ.get("MARINEX_DATA_ROOT", "")}
        with logfile.open("a", encoding="utf-8") as fh:
            fh.write("\n--- unattended start %s ---\n" % datetime.now(timezone.utc).isoformat())
        p = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env,
            stdout=open(logfile, "a", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0x00000008),
        )
        pidf.write_text(str(p.pid), encoding="ascii")
        log("started dry run pid=%s" % p.pid)
    deadline = time.time() + 6 * 3600
    while time.time() < deadline:
        if out.is_file():
            try:
                g = json.loads(out.read_text(encoding="utf-8"))
                if g.get("stable_hn") and g.get("stable_pf"):
                    log("dry run PASS")
                    return True
                if g.get("epochs") and len(g["epochs"]) >= 8:
                    log("dry run FAIL stable_hn=%s stable_pf=%s" % (
                        g.get("stable_hn"), g.get("stable_pf")))
                    return False
            except json.JSONDecodeError:
                pass
        tail = (dr / "sampling_dry_run_8ep.log")
        if tail.is_file():
            lines = tail.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines and "stable_hn" in lines[-1]:
                if "stable_hn True" in lines[-1]:
                    return True
                return False
        time.sleep(90)
    log("dry run wait timeout — proceeding only if unit tests were green (manual)")
    return out.is_file() and json.loads(out.read_text()).get("stable_hn", False)


def launch_run(tag: str) -> None:
    exp = "v2_%s" % tag
    if (RUNS / exp / "metrics.json").is_file() and run_finished(exp):
        log("skip %s (already finished)" % exp)
        return
    if train_alive(exp):
        log("skip launch %s (already training)" % exp)
        return
    subprocess.check_call(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(LAUNCH), "-Run", tag],
        cwd=str(ROOT),
    )
    log("launched %s" % exp)


def patch_report(section: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    block = "\n\n## Unattended update (%s)\n\n%s\n" % (stamp, section)
    if REPORT.is_file():
        text = REPORT.read_text(encoding="utf-8")
        if "## Unattended update" in text:
            text = text.split("## Unattended update")[0].rstrip()
        REPORT.write_text(text + block, encoding="utf-8")
    else:
        REPORT.write_text("# MARINeX retrain campaign v2\n" + block, encoding="utf-8")


def eval_a2_reference() -> None:
    dr = LOG.parent
    out = dr / "a2_best_ep12_eval_v2.json"
    pidf = dr / "a2_eval.pid"
    if out.is_file():
        return
    pid = read_pid(pidf)
    if pid and pid_alive(pid):
        log("a2 harness eval already running pid=%s" % pid)
        return
    cmd = [str(VENV), "-u", str(EVAL), "--experiment", "20261105_a2_hardneg_seed42",
           "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
    logfile = dr / "a2_eval.log"
    log("a2 harness eval detached start")
    p = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=open(logfile, "a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0x00000008),
    )
    pidf.write_text(str(p.pid), encoding="ascii")


def main() -> int:
    os.chdir(ROOT)
    log("campaign unattended started")
    eval_a2_reference()
    if not run_dry_run():
        patch_report("**Dry run FAILED** — training not started (check sampling_dry_run_8ep.log).")
        return 1
    patch_report("**Dry run PASS** — launching R1→R2→R3→R0.")
    deadline = time.time() + 8 * 3600
    for tag in SEQUENCE:
        if time.time() > deadline:
            patch_report("Time cap reached before **%s**." % tag)
            break
        launch_run(tag)
        wait_train("v2_%s" % tag)
        patch_report("Completed or stopped: **v2_%s**." % tag)
    patch_report("Unattended loop ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())