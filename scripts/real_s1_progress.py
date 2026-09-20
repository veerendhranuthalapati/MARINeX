"""
MARINeX REAL_S1_V1 acquisition — live progress dashboard (read-only).

    python scripts/real_s1_progress.py            # single snapshot
    python scripts/real_s1_progress.py --watch    # refresh every 5s

Reads only: download_progress.json (written by prepare_real_s1_full.py every
10s), cache_index.csv, manifest/split for per-split breakdown, the pipeline
log, and disk free space under $MARINEX_DATA_ROOT. Never mutates anything.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import storage  # noqa: E402

_MIB = 1024 ** 2
_GIB = 1024 ** 3

PROC_REL = Path("processed/sentinel1")
LOG_FILE = Path("logs/prepare_full.out.log")


def _root() -> Path:
    return storage.data_root()


def _age_s(file: Path) -> float:
    try:
        return time.time() - file.stat().st_mtime
    except OSError:
        return -1.0


def _fmt_age(age: float) -> str:
    if age < 0:
        return "n/a"
    if age < 60:
        return "%.0fs ago" % age
    if age < 3600:
        return "%.1fmin ago" % (age / 60)
    return "%.1fh ago" % (age / 3600)


def load_index(root: Path) -> list:
    idx = root / PROC_REL / "cache_index.csv"
    if not idx.exists():
        return []
    with open(idx, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_split(root: Path) -> dict:
    sp = Path("data/splits/real_s1_v1_split.json")
    if not sp.exists():
        return {}
    return json.loads(sp.read_text(encoding="utf-8"))


def log_tail(root: Path, n: int = 400) -> list:
    lg = root / LOG_FILE
    if not lg.exists():
        return []
    data = lg.read_text(encoding="utf-8", errors="replace").splitlines()
    return data[-n:]


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def snapshot(root: Path) -> dict:
    out = {"ts": time.strftime("%H:%M:%S %d%b%Y", time.localtime())}

    # --- stage: last meaningful pipeline line ---------------------------------
    lines = log_tail(root)
    job_hdr = next((ln for ln in reversed(lines)
                    if ln.startswith("=== job ") or "=== FINAL ===" in ln), "")
    stage = next((ln.strip() for ln in reversed(lines)
                  if ln.strip() and not ln.startswith("=== job")
                  and not ln.startswith("   [")), "")
    if "=== FINAL ===" in job_hdr or "cached+verified scenes: 3020 / 3020" in stage:
        stage = "COMPLETE — all 3020 scenes cached+verified"
    out["job_header"] = job_hdr.strip("=").strip()
    out["stage"] = stage

    # --- live phase (download / extract / cache) -------------------------------
    pj = root / PROC_REL / "download_progress.json"
    if pj.exists():
        try:
            p = json.loads(pj.read_text(encoding="utf-8"))
            if p.get("unit") != "bytes":
                p.setdefault("phase", "cache")
            out["live"] = dict(p)
            out["live"]["last_update"] = _fmt_age(_age_s(pj))
        except (ValueError, OSError):
            pass

    # --- cache -----------------------------------------------------------------
    rows = load_index(root)
    verified = [r for r in rows if r.get("status") == "verified"]
    out["manifest_rows"] = 3020
    out["cached"] = {
        "n_npz": len([p for p in (root / PROC_REL / "cache").glob("*.npz")]) if
        (root / PROC_REL / "cache").exists() else 0,
        "verified": len(verified),
        "per_split": {k: v for k, v in Counter(
            (r.get("dataset_split") or "?").upper()
            for r in verified).items()},
    }

    # --- lock / lock holder ------------------------------------------------------
    lock = root / PROC_REL / "prepare.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text(encoding="utf-8").strip())
            out["worker"] = "pid %d %s" % (pid, "RUNNING" if _pid_alive(pid) else "STALE")
        except (ValueError, OSError):
            out["worker"] = "lock present (unreadable)"
    else:
        out["worker"] = "no lock (worker exited)"

    # --- disk free ---------------------------------------------------------------
    try:
        import shutil
        free = shutil.disk_usage(str(root)).free
        out["disk_free_gib"] = round(free / _GIB, 2)
    except OSError:
        out["disk_free_gib"] = None
    return out


def render(s: dict) -> str:
    L = []
    L.append("REAL_S1_V1 acquisition  @  %s" % s["ts"])
    L.append("-" * 64)
    L.append("worker : %s" % s.get("worker", "?"))
    L.append("cached : %d npz / %d verified  [%s]" % (
        s["cached"]["n_npz"], s["cached"]["verified"],
        ", ".join("%s=%d" % kv for kv in sorted(s["cached"]["per_split"].items()))
        or "none"))
    if s.get("disk_free_gib") is not None:
        L.append("disk   : %.2f GiB free" % s["disk_free_gib"])
    L.append("stage  : %s" % s.get("stage", "?"))
    if "live" in s:
        d = s["live"]
        phase = d.get("phase", "download")
        label = d.get("label") or d.get("archive") or "?"
        pct = d.get("pct", 0.0)
        done, total = d.get("done"), d.get("total")
        eta = ("unknown" if not d.get("eta_h") else ("%.1fh" % d["eta_h"]))
        if d.get("unit") == "bytes":
            st = "%.2f/%.2f GiB" % ((done or 0) / _GIB, (total or 0) / _GIB)
            rt = "%s MB/s" % (("%.2f" % (d.get("rate", 0.0) / _MIB)) if d.get("rate") else "?")
        else:
            st = "%.0f/%.0f samples" % (done or 0, total or 0)
            rt = "%s/s" % (("%.2f" % d.get("rate", 0.0)) if d.get("rate") else "?")
        L.append("live  : %s | %s" % (phase, label))
        L.append("   %6.2f%%  (%s)  |  %s  |  ETA %s  |  update %s" % (
            pct, st, rt, eta, d.get("last_update")))
    else:
        L.append("live  : idle (between phases / download finished)")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="REAL_S1_V1 acquisition dashboard")
    ap.add_argument("--watch", action="store_true", help="refresh every 5s")
    args = ap.parse_args()
    root = _root()
    if args.watch:
        try:
            while True:
                os.system("cls" if os.name == "nt" else "clear")
                print(render(snapshot(root)), flush=True)
                time.sleep(5)
        except KeyboardInterrupt:
            return 0
    print(render(snapshot(root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())