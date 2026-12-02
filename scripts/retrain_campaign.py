"""
MARINeX retrain campaign v2 orchestrator (detached training + phased report).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.training.retrain_v2_config import load_retrain_v2_budget  # noqa: E402
DATE = "2026-11-29"
REPORT = ROOT / f"reports/retrain_campaign_{DATE}.md"
VENV = ROOT / ".venv312" / "Scripts" / "python.exe"
TRAIN = ROOT / "scripts" / "real_s1_train.py"
EVAL = ROOT / "scripts" / "retrain_eval.py"


def data_root() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def disk_free_gb(path: Path) -> float:
    u = shutil.disk_usage(path)
    return u.free / (1024 ** 3)


def run_detached(cmd: list, log: Path, pid_file: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    with log.open("w", encoding="utf-8") as fh:
        p = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0x00000008),
        )
    pid_file.write_text(str(p.pid), encoding="utf-8")
    return p.pid


def train_cli_for_run(run_tag: str, extra: List[str] | None = None) -> List[str]:
    """CLI argv for one v2_R* run (max_epochs + patience 6 early stop by default)."""
    b = load_retrain_v2_budget()
    exp = "v2_%s" % run_tag
    cmd = [
        str(VENV),
        "-u",
        str(TRAIN),
        "--experiment",
        exp,
        "--stop-after-epoch",
        str(b["max_epochs"]),
        "--patience",
        str(b["early_stopping_patience"]),
        "--selection",
        "full_val",
    ]
    if extra:
        cmd.extend(extra)
    return cmd


def phase0(args):
    dr = data_root() / "_retrain_v2"
    dr.mkdir(parents=True, exist_ok=True)
    (dr / "disk_at_start.txt").write_text(
        "free_gb=%.2f\n" % disk_free_gb(dr), encoding="utf-8")
    if args.sanity_only or args.phase <= 0:
        log = dr / "sanity_gate.log"
        pid = dr / "sanity_gate.pid"
        cmd = [str(VENV), "-u", str(EVAL), "--sanity-gate"]
        if args.detached:
            run_detached(cmd, log, pid)
            print("sanity gate detached pid", pid.read_text(), "log", log)
        else:
            subprocess.check_call(cmd, cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)})
    print("report", REPORT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--detached", action="store_true", default=True)
    args = ap.parse_args()
    phase0(args)


if __name__ == "__main__":
    main()