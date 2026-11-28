"""Live, read-only dashboard for a REAL_S1 training run.

    python scripts/real_s1_dashboard.py [--experiment ID] [--port 8765]

Serves http://127.0.0.1:<port>/ (localhost only). The page polls /api/status
every few seconds; every value shown is read from files the trainer and
supervisor already write (logs/gpu_health.jsonl, logs/training.log,
history.csv, config.yaml, *_supervisor.log, *_train.pid). Nothing here touches
the training process: liveness is checked with OpenProcess/GetExitCodeProcess
(never os.kill, which terminates processes on Windows).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "real_s1"
SOS_VV_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42"
TELEMETRY_STALE_S = 60.0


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
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def read_pid(path: Path):
    try:
        return int(path.read_text(encoding="ascii", errors="ignore").strip() or 0)
    except (OSError, ValueError):
        return None


def tail_lines(path: Path, n: int, max_bytes: int = 4_000_000):
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - max_bytes))
        data = fh.read()
    text = data.decode("utf-8", errors="replace")
    if "\x00" in text:  # UTF-16 file written by an older supervisor
        text = data.decode("utf-16", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-n:]


def latest_experiment() -> str:
    """Most recently touched run (telemetry, training log, or config)."""
    cands = [p for p in RUNS.iterdir() if p.is_dir() and not p.name.endswith(".integrity.json")]
    if not cands:
        raise SystemExit("no runs under %s" % RUNS)

    def score(p: Path) -> float:
        s = 0.0
        for rel in ("logs/gpu_health.jsonl", "logs/training.log", "config.yaml", "metrics.json"):
            f = p / rel
            if f.exists():
                s = max(s, f.stat().st_mtime)
        return s

    return max(cands, key=score).name


def discover_jobs() -> list:
    """Read-only progress from known job log paths."""
    import re
    jobs = []

    def job_from_log(name: str, path: Path, parser):
        if not path.exists():
            return
        lines = tail_lines(path, 500)
        age = time.time() - path.stat().st_mtime
        info = parser(lines, age)
        if info:
            jobs.append({"name": name, "log_path": str(path.relative_to(ROOT)), **info})

    def parse_hn(lines, age):
        if not lines:
            return None
        finished = any("wrote " in ln and "hard_negatives" in ln for ln in lines)
        m = re.search(r"\[hn\] (\d+) images", lines[-1]) if lines else None
        done = int(m.group(1)) if m else None
        return {"stage": "hard-negative index", "progress": done, "total": 1798,
                "status": "completed" if finished else ("running" if age < 120 else "idle"),
                "elapsed_hint": lines[-1][:80], "tail": lines[-8:]}

    def parse_eval(name, lines, age, pat_done):
        finished = any(pat_done in ln for ln in lines)
        return {"stage": name, "progress": None, "total": None,
                "status": "completed" if finished else ("running" if age < 300 else "idle"),
                "tail": lines[-8:]}

    bf = blob_feas_job_card()
    if bf["progress"] or bf.get("worker_alive") or (blob_feas_out_dir() / "run.log").exists():
        jobs.append(bf)

    job_from_log("Hard-negative index (TRAIN)", ROOT / "reports" / "real_s1_eval" / "hn_index_build.log", parse_hn)
    for label, sub in (("Baseline eval · best", "checkpoint_best"), ("Baseline eval · last", "checkpoint_last")):
        p = ROOT / "reports" / "real_s1_eval" / "full_20261105_slow_seed42" / sub / "eval.log"
        if p.exists():
            lines = tail_lines(p, 200)
            age = time.time() - p.stat().st_mtime
            jobs.append({
                "name": label, "log_path": str(p.relative_to(ROOT)),
                "stage": "full VAL evaluation", "status": "completed" if lines else "idle",
                "tail": lines[-6:], "progress": 386 if any("n_scenes" in ln for ln in lines) else None,
                "total": 386,
            })

    r1 = background_job()
    if r1:
        jobs.insert(0, {"name": "Round-1 measurement chain", "log_path": str(JOB_LOG.relative_to(ROOT)),
                          "stage": r1.get("phase") or "round1", "progress": r1.get("done"),
                          "total": r1.get("total"), "status": "completed" if r1.get("finished") else
                          ("running" if r1.get("running") else "idle"), "tail": r1.get("tail", [])})
    return jobs


def checkpoint_status(exp_dir: Path) -> dict:
    ck = {}
    for name in ("checkpoint_best.pt", "checkpoint_last.pt", "checkpoint_preeval.pt"):
        p = exp_dir / "checkpoints" / name
        if p.exists():
            ck[name] = {"bytes": p.stat().st_size, "mtime": p.stat().st_mtime,
                        "mtime_iso": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()}
    best = {}
    mp = exp_dir / "metrics.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            b = m.get("best") or {}
            best = {
                "epoch": b.get("epoch"), "val_dice": b.get("val_dice"),
                "selected_threshold": b.get("selected_threshold"),
                "selection_key": m.get("selection_key") or b.get("selection_key"),
                "global_precision_reachable_0_70": (b.get("global") or {}).get("precision"),
            }
            if "operating_point_global" in m:
                best["op_global_reachable"] = m["operating_point_global"].get("reachable")
        except Exception:  # noqa: BLE001
            pass
    resume = (exp_dir / "checkpoints" / "checkpoint_last.pt").exists() or \
        (exp_dir / "checkpoints" / "checkpoint_preeval.pt").exists()
    return {"files": ck, "best_metrics": best, "resume_available": resume}


def derive_state(train_alive, sup_alive, done, age, last, log_tail) -> str:
    if done:
        if any("early stopping" in ln for ln in log_tail):
            return "EARLY STOPPED"
        return "COMPLETED"
    if not train_alive and not sup_alive:
        return "IDLE"
    if not train_alive and sup_alive:
        return "RESUMING"
    if age is None or age > TELEMETRY_STALE_S:
        return "FAILED" if not train_alive else "STALLED"
    st = (last or {}).get("stage") or ""
    if st == "thermal_pause":
        return "PAUSED_THERMAL"
    if st == "validation":
        return "VALIDATING"
    if st == "checkpoint":
        return "CHECKPOINTING"
    if st in ("data_load", "host_to_device"):
        return "RUNNING"
    return "RUNNING"


def load_cfg(exp_dir: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}


def parse_ts(s):
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:  # noqa: BLE001
        return None


_SOS_STEP_LINE = re.compile(r"^(\S+)\s+epoch\s+(\d+)/\d+\s+step\s+(\d+)/(\d+)")


def sos_vv_step_samples(exp_dir: Path, max_lines: int = 800) -> list:
    """Parse SOS trainer ``logs/training.log`` step lines for live speed."""
    out = []
    for ln in tail_lines(exp_dir / "logs" / "training.log", max_lines):
        m = _SOS_STEP_LINE.match(ln.strip())
        if not m:
            continue
        t = parse_ts(m.group(1))
        if t is None:
            continue
        out.append({"t": t, "epoch": int(m.group(2)), "step": int(m.group(3))})
    return out


def _sos_wall_steps_per_sec(history: list, steps_per_epoch: int | None) -> float | None:
    if not history or not steps_per_epoch:
        return None
    rates = []
    for row in history:
        es = row.get("epoch_seconds")
        if es and float(es) > 0:
            rates.append(float(steps_per_epoch) / float(es))
    if not rates:
        return None
    return sum(rates) / len(rates)


def sos_vv_train_speed(
    samples: list,
    now: float,
    display_epoch: int | None,
    step_in_epoch: int | None,
    steps_per_epoch: int | None,
    paused: bool,
    history: list | None = None,
    window_s: float = 600.0,
    min_span_s: float = 45.0,
) -> tuple:
    """``steps_per_sec``, train-only ETA (compute), ``steps_per_min`` (wall-inclusive when hot)."""
    del paused
    wall_rate = _sos_wall_steps_per_sec(history or [], steps_per_epoch)
    if not samples or display_epoch is None:
        eta = None
        if wall_rate and steps_per_epoch and step_in_epoch is not None:
            eta = max(0.0, steps_per_epoch - step_in_epoch) / wall_rate
        return wall_rate, eta, (wall_rate * 60.0 if wall_rate else None)
    same = [s for s in samples if s["epoch"] == display_epoch]
    win = [s for s in same if s["t"] >= now - window_s]
    if len(win) < 2:
        win = same[-60:]
    rate = None
    if len(win) >= 2 and win[-1]["t"] > win[0]["t"] and win[-1]["step"] > win[0]["step"]:
        span = win[-1]["t"] - win[0]["t"]
        if span >= min_span_s:
            rate = (win[-1]["step"] - win[0]["step"]) / span
    if rate is None:
        rate = wall_rate
    eta = None
    if rate and steps_per_epoch and step_in_epoch is not None:
        eta = max(0.0, steps_per_epoch - step_in_epoch) / rate
    spm = rate * 60.0 if rate else None
    return rate, eta, spm


JOB_LOG = ROOT / "reports" / "real_s1_round1" / "run_chain.log"
_LIVE = {"t": 0.0, "row": None, "series": []}
BLOB_FEAS_SCENE_TARGET = 3344
_BLOB_FEAS_RATE = {"t": 0.0, "n": 0, "rate": None}


def blob_feas_out_dir() -> Path:
    root = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    if root:
        return Path(root).expanduser().resolve() / "_blob_feas"
    return Path.home() / "marinex_data" / "_blob_feas"


def count_csv_data_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as fh:
        n = sum(1 for _ in fh)
    return max(0, n - 1)


def ascii_log_tail(path: Path, n: int = 400) -> list:
    out = []
    for ln in tail_lines(path, n):
        s = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in ln).strip()
        if s:
            out.append(s)
    return out


def blob_feas_job_card() -> dict:
    out_dir = blob_feas_out_dir()
    log_path = out_dir / "run.log"
    scenes = count_csv_data_rows(out_dir / "scenes.csv")
    blobs = count_csv_data_rows(out_dir / "blobs.csv")
    sanity = _read_json(out_dir / "sanity.json") or {}
    eval_ok = (out_dir / "eval_summary.json").is_file()
    lock_pid = read_pid(out_dir / ".blob_feas.lock")
    alive = pid_alive(lock_pid) if lock_pid else False
    tail_all = ascii_log_tail(log_path, 300) if log_path.exists() else []
    keys = ("extract", "sanity", "eval", "verdict", "repair", "SANITY")
    tail = [t for t in tail_all if any(k in t for k in keys)]
    if not tail:
        tail = tail_all[-12:]
    else:
        tail = tail[-12:]
    sane = bool(sanity) and all(v.get("ok") for v in sanity.values() if isinstance(v, dict))
    if eval_ok:
        stage, status = "eval complete", "completed"
    elif alive and scenes >= BLOB_FEAS_SCENE_TARGET:
        stage, status = "sklearn eval", "running"
    elif alive:
        stage, status = "extract + blob features", "running"
    elif scenes >= BLOB_FEAS_SCENE_TARGET and not eval_ok:
        stage, status = "eval pending", "idle"
    else:
        stage, status = "extract", "idle" if scenes == 0 else "idle"
    rel_log = str(log_path) if log_path.exists() else ""
    try:
        rel_log = str(log_path.relative_to(ROOT))
    except ValueError:
        pass
    return {
        "name": "Blob feasibility (REAL_S1)",
        "log_path": rel_log,
        "stage": stage,
        "progress": scenes,
        "total": BLOB_FEAS_SCENE_TARGET,
        "status": status,
        "blobs_rows": blobs,
        "sanity_ok": sane if sanity else None,
        "eval_summary": eval_ok,
        "worker_pid": lock_pid,
        "worker_alive": alive,
        "tail": tail,
    }


def live_gpu():
    """Direct nvidia-smi read (cached 2 s) + 60-min ring buffer, independent of
    any training run's telemetry file."""
    import subprocess
    now = time.time()
    if now - _LIVE["t"] < 2.0:
        return _LIVE["row"]
    _LIVE["t"] = now
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used,memory.total,"
             "clocks.current.sm,clocks.max.sm,fan.speed",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        t, u, p, m, mt = [float(x) for x in parts[:5]]
        sm = parts[5] if len(parts) > 5 else ""
        sm_max = parts[6] if len(parts) > 6 else ""
        fan = parts[7] if len(parts) > 7 else ""
        row = {"t": now, "temp": t, "util": u, "power": p, "vram": m, "vram_total": mt,
               "sm_clock": sm, "sm_clock_max": sm_max, "fan": fan}
    except Exception:  # noqa: BLE001
        row = None
    _LIVE["row"] = row
    if row:
        _LIVE["series"].append({"t": now, "temp": row["temp"], "util": row["util"], "stage": "job"})
        _LIVE["series"] = [s for s in _LIVE["series"] if s["t"] >= now - 3600]
    return row


def background_job():
    """Progress of the Round-1 measurement chain (reports/real_s1_round1/run_chain.log)."""
    import re
    lines = tail_lines(JOB_LOG, 400)
    if not lines:
        return None
    age = time.time() - JOB_LOG.stat().st_mtime
    finished = any(ln.startswith("chain exit=") for ln in lines)
    phase, done, total = None, None, None
    for ln in reversed(lines):
        m = re.match(r"\[(crops)\] batch (\d+)/(\d+)", ln) or re.match(r"\[(val)\] (\d+)/(\d+)", ln)
        if m:
            phase, done, total = m.group(1), int(m.group(2)), int(m.group(3))
            break
        if ln.startswith("[probe]"):
            phase = "probe"
            break
    probe_n = sum(1 for ln in lines if ln.startswith("[probe]"))
    if phase == "probe":
        done, total = probe_n, 8
    if any("real_s1_round1\\probe_batch_thermal.json" in ln or "probe_batch_thermal.json" in ln for ln in lines):
        phase = "probe"
    return {"phase": phase, "done": done, "total": total, "age_s": age,
            "finished": finished, "running": (not finished) and age < 120,
            "tail": lines[-12:]}


def status_sos_vv() -> dict:
    """Phase 0.9 SOS VV experiment — same JSON shape as ``status()`` for the live HTML UI."""
    exp_dir = SOS_VV_DIR
    now = time.time()
    live = live_gpu()
    cfg = _read_json(exp_dir / "config.json") or {}
    epochs_total = int(cfg.get("max_epochs") or 30)
    batch = int(cfg.get("batch_size") or 2)
    n_train = 3354
    steps_per_epoch = math.ceil(n_train / max(batch, 1))

    thermal = _read_json(exp_dir / "thermal_state.json") or {}
    latch_path = ROOT / "artifacts" / "ml_v2" / "thermal_emergency_latch.json"
    lock_path = exp_dir / "training.lock"
    lock = _read_json(lock_path) if lock_path.is_file() else None
    train_pid = int(lock["pid"]) if isinstance(lock, dict) and lock.get("pid") else None
    train_alive = pid_alive(train_pid) if train_pid else False

    prog = _read_json(exp_dir / "train_progress.json") or {}
    history_raw = _read_json(exp_dir / "epoch_history.json") or []
    history = []
    for row in history_raw if isinstance(history_raw, list) else []:
        history.append({
            "epoch": row.get("epoch"),
            "train_loss": row.get("train_loss"),
            "train_dice": row.get("train_dice", ""),
            "val_loss": row.get("val_loss"),
            "val_dice": row.get("val_dice"),
            "val_iou": row.get("val_iou"),
            "val_precision": row.get("val_precision"),
            "val_recall": row.get("val_recall"),
            "epoch_seconds": row.get("epoch_seconds"),
            "gpu_temp_c": row.get("gpu_temp_c"),
        })

    if prog.get("epoch") is not None:
        display_epoch = int(prog["epoch"]) + 1
    elif history:
        display_epoch = int(history[-1]["epoch"]) + 1
    else:
        display_epoch = None
    step_in_epoch = prog.get("step_in_epoch")
    if prog.get("steps_per_epoch"):
        steps_per_epoch = int(prog["steps_per_epoch"])
    sup_state_doc = _read_json(exp_dir / "supervisor_state.json") or {}
    sup_pid = read_pid(exp_dir / "supervisor.pid")
    sup_alive = pid_alive(sup_pid) if sup_pid else False
    latch_reason = None
    if thermal.get("paused") or prog.get("paused"):
        state = "COOLING"
    elif sup_state_doc.get("state") in ("WAITING_COOLDOWN", "CHILD_EXIT_RECOVER"):
        state = sup_state_doc.get("state")
    elif latch_path.is_file():
        latch = _read_json(latch_path) or {}
        latch_reason = latch.get("reason", "thermal emergency latch")
        state = "THERMAL_LATCH"
    elif train_alive:
        state = "TRAINING"
    else:
        state = "IDLE"

    log_tail = tail_lines(exp_dir / "logs" / "training.log", 30)
    if not log_tail:
        log_tail = tail_lines(exp_dir / "launcher.log", 25)

    thermal_lines = []
    evp = exp_dir / "thermal_events.jsonl"
    if evp.is_file():
        thermal_lines = [ln.strip() for ln in tail_lines(evp, 8, max_bytes=500_000)]

    paused_now = bool(thermal.get("paused") or prog.get("paused"))
    stage = "thermal_pause" if paused_now else "train"
    if live and _LIVE["series"]:
        _LIVE["series"][-1]["stage"] = stage

    series = [
        {"t": s["t"], "temp": s.get("temp"), "util": s.get("util"), "stage": s.get("stage", "train")}
        for s in _LIVE["series"]
        if s.get("temp") is not None
    ]
    pause_samples = sum(1 for s in series if s.get("stage") == "thermal_pause" and s["t"] >= now - 3600)

    step_samples = sos_vv_step_samples(exp_dir)
    rate, eta_epoch, steps_per_min = sos_vv_train_speed(
        step_samples,
        now,
        display_epoch,
        int(step_in_epoch) if step_in_epoch is not None else None,
        steps_per_epoch,
        paused_now,
        history=history_raw if isinstance(history_raw, list) else [],
    )
    epoch_wall_eta = None
    if history and step_in_epoch is not None and steps_per_epoch:
        secs = [float(r["epoch_seconds"]) for r in history if r.get("epoch_seconds")]
        if secs:
            avg_wall = sum(secs) / len(secs)
            epoch_wall_eta = avg_wall * (1.0 - float(step_in_epoch) / float(steps_per_epoch))

    last = None
    if live:
        last = {
            "t": now,
            "stage": stage,
            "epoch": display_epoch,
            "step": step_in_epoch,
            "temp": live.get("temp"),
            "util": live.get("util"),
            "power": live.get("power"),
            "vram": live.get("vram"),
            "vram_total": live.get("vram_total"),
            "sm_clock": live.get("sm_clock"),
            "fan": live.get("fan"),
        }

    cuda = _read_json(exp_dir / "cuda_smoke.json") or {}
    safety = _safety()
    loss_hint = ""
    if prog.get("last_loss") is not None:
        loss_hint = " · step loss %.4f" % float(prog["last_loss"])
    latch_note = (" · LATCHED: %s" % latch_reason) if latch_reason else ""
    pacing = (
        "thermal_pause_c=%s thermal_resume_c=%s · SOS VV · cuda_smoke=%s%s · pauses=%s%s"
        % (
            safety.get("pause_c", 86),
            safety.get("resume_c", 80),
            "PASS" if cuda.get("passed") else "pending",
            loss_hint,
            prog.get("thermal_pauses", "–"),
            latch_note,
        )
    )

    return {
        "experiment": "sos_vv_baseline_seed42",
        "track": "sos_vv",
        "now": now,
        "state": state,
        "telemetry_age_s": 0.0 if live else None,
        "train_pid": train_pid,
        "train_alive": train_alive,
        "supervisor_pid": sup_pid,
        "supervisor_alive": sup_alive,
        "supervisor_state": sup_state_doc,
        "cooldown_elapsed_s": thermal.get("cooldown_elapsed_s"),
        "cooldown_required_s": thermal.get("cooldown_required_s"),
        "epochs_total": epochs_total,
        "steps_per_epoch": steps_per_epoch,
        "epoch": display_epoch,
        "step_in_epoch": step_in_epoch,
        "steps_per_sec": rate,
        "steps_per_min": steps_per_min,
        "eta_epoch_train_s": eta_epoch,
        "eta_epoch_wall_s": epoch_wall_eta,
        "last": last,
        "series": series,
        "pause_samples_in_window": pause_samples,
        "thermal_log": thermal_lines[-5:],
        "pacing": pacing,
        "history": history,
        "log_tail": log_tail if isinstance(log_tail, list) else [],
        "supervisor_tail": [],
        "live": live,
        "live_series": list(_LIVE["series"]),
        "jobs": [],
        "checkpoints": checkpoint_status(exp_dir) if exp_dir.is_dir() else {},
        "preflight": _read_json(exp_dir / "preflight.json") or {},
        "safety": safety,
    }


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def status_blob_feas() -> dict:
    """Read-only status for scripts/blob_feasibility.py outputs under _blob_feas/."""
    now = time.time()
    job = blob_feas_job_card()
    live = live_gpu()
    scenes = int(job["progress"])
    global _BLOB_FEAS_RATE  # noqa: PLW0603
    if _BLOB_FEAS_RATE["n"] and scenes > _BLOB_FEAS_RATE["n"] and now > _BLOB_FEAS_RATE["t"]:
        _BLOB_FEAS_RATE["rate"] = (scenes - _BLOB_FEAS_RATE["n"]) / (now - _BLOB_FEAS_RATE["t"])
    _BLOB_FEAS_RATE["t"] = now
    _BLOB_FEAS_RATE["n"] = scenes
    rate = _BLOB_FEAS_RATE["rate"]
    if job.get("eval_summary"):
        state = "COMPLETED"
    elif job.get("worker_alive") and scenes >= BLOB_FEAS_SCENE_TARGET:
        state = "EVALUATING"
    elif job.get("worker_alive"):
        state = "EXTRACTING"
    elif scenes >= BLOB_FEAS_SCENE_TARGET and not job.get("eval_summary"):
        state = "EVAL_PENDING"
    else:
        state = "IDLE"
    eta = (BLOB_FEAS_SCENE_TARGET - scenes) / rate if rate and scenes < BLOB_FEAS_SCENE_TARGET else None
    if state == "EVALUATING" and job.get("worker_alive"):
        eta = None
    scenes_per_min = rate * 60.0 if rate else None
    log_tail = job.get("tail") or []
    return {
        "experiment": "blob_feasibility (_blob_feas)",
        "track": "blob_feas",
        "now": now,
        "state": state,
        "telemetry_age_s": None,
        "train_pid": job.get("worker_pid"),
        "train_alive": bool(job.get("worker_alive")),
        "supervisor_pid": None,
        "supervisor_alive": False,
        "epochs_total": 2,
        "steps_per_epoch": BLOB_FEAS_SCENE_TARGET,
        "epoch": 1 if scenes < BLOB_FEAS_SCENE_TARGET else 2,
        "step_in_epoch": scenes if scenes < BLOB_FEAS_SCENE_TARGET else 0,
        "steps_per_sec": rate,
        "eta_epoch_train_s": eta,
        "last": live,
        "series": [],
        "pause_samples_in_window": 0,
        "thermal_log": [],
        "pacing": None,
        "history": [],
        "log_tail": log_tail,
        "supervisor_tail": [
            "scenes %d / %d · blobs %s" % (scenes, BLOB_FEAS_SCENE_TARGET, job.get("blobs_rows")),
            "sanity folded: %s" % job.get("sanity_ok"),
            "eval_summary.json: %s" % job.get("eval_summary"),
            "worker pid %s %s" % (job.get("worker_pid"), "alive" if job.get("worker_alive") else "not running"),
        ],
        "live": live,
        "live_series": list(_LIVE["series"]),
        "jobs": [job],
        "checkpoints": {},
        "preflight": {},
        "safety": _safety(),
        "blob_feas": job,
        "scenes_per_min": scenes_per_min,
    }


def status(exp: str) -> dict:
    exp_dir = RUNS / exp
    now = time.time()
    live = live_gpu()
    cfg = load_cfg(exp_dir)
    epochs_total = int(cfg.get("epochs") or 0)
    per_step = int(cfg.get("batch_size") or 1) * int(cfg.get("grad_accumulation") or 1)
    n_imgs = int(cfg.get("train_images") or 0)
    crops = int(cfg.get("crops_per_image") or 1)
    steps_per_epoch = math.ceil(n_imgs * crops / max(per_step, 1)) if n_imgs else None

    samples = []
    for ln in tail_lines(exp_dir / "logs" / "gpu_health.jsonl", 2000):
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if d.get("event") not in (None, "sample"):
            continue
        t = parse_ts(d.get("timestamp", ""))
        if t is None:
            continue
        samples.append({"t": t, "stage": d.get("stage"), "epoch": d.get("epoch"),
                        "step": d.get("global_step"), "temp": d.get("temperature_c"),
                        "util": d.get("utilization_pct"), "power": d.get("power_w"),
                        "vram": d.get("memory_used_mb"), "vram_total": d.get("memory_total_mb")})
    last = samples[-1] if samples else None

    # steps/sec from training-stage samples in the last ~5 minutes of the same epoch
    rate = None
    if last and last.get("step") is not None:
        win = [s for s in samples if s["t"] >= last["t"] - 300 and s["epoch"] == last["epoch"]
               and s["step"] is not None and s["stage"] != "validation"]
        if len(win) >= 2 and win[-1]["t"] > win[0]["t"] and win[-1]["step"] > win[0]["step"]:
            rate = (win[-1]["step"] - win[0]["step"]) / (win[-1]["t"] - win[0]["t"])

    sup_pid = read_pid(RUNS / ("%s_supervisor.pid" % exp))
    train_pid = read_pid(RUNS / ("%s_train.pid" % exp))
    train_alive = pid_alive(train_pid) if train_pid else False
    sup_alive = pid_alive(sup_pid) if sup_pid else False

    log_tail = tail_lines(exp_dir / "logs" / "training.log", 40)
    done = any(ln.startswith("DONE in") for ln in log_tail)
    age = (now - last["t"]) if last else None
    state = derive_state(train_alive, sup_alive, done, age, last, log_tail)
    jobs = discover_jobs()
    any_job_running = any(j.get("status") == "running" for j in jobs)
    if state == "IDLE" and any_job_running:
        state = "MEASURING"
    elif state == "IDLE" and not train_alive:
        state = "IDLE"

    history = []
    hp = exp_dir / "history.csv"
    if hp.exists():
        with open(hp, newline="", encoding="utf-8") as fh:
            history = list(csv.DictReader(fh))

    pauses = sum(1 for s in samples if s["stage"] == "thermal_pause")
    thermal_lines = [ln.strip() for ln in log_tail if "[thermal]" in ln]

    epoch = last["epoch"] if last else None
    step_in_epoch = None
    if last and steps_per_epoch and last["step"] is not None and epoch:
        # global_step restarts from 0 on a plain resume; clamp into the epoch
        step_in_epoch = last["step"] - (epoch - 1) * steps_per_epoch
        if step_in_epoch < 0 or step_in_epoch > steps_per_epoch:
            step_in_epoch = last["step"] % steps_per_epoch
    eta_epoch = None
    if rate and steps_per_epoch and step_in_epoch is not None and state in ("TRAINING", "COOLING"):
        eta_epoch = (steps_per_epoch - step_in_epoch) / rate

    return {
        "experiment": exp, "now": now, "state": state,
        "telemetry_age_s": age, "train_pid": train_pid, "train_alive": train_alive,
        "supervisor_pid": sup_pid, "supervisor_alive": sup_alive,
        "epochs_total": epochs_total, "steps_per_epoch": steps_per_epoch,
        "epoch": epoch, "step_in_epoch": step_in_epoch, "steps_per_sec": rate,
        "eta_epoch_train_s": eta_epoch, "last": last,
        "series": [{"t": s["t"], "temp": s["temp"], "util": s["util"], "stage": s["stage"]}
                   for s in samples if s["t"] >= now - 3600],
        "pause_samples_in_window": pauses, "thermal_log": thermal_lines[-5:],
        "pacing": next((ln for ln in tail_lines(exp_dir / "logs" / "training.log", 400)
                        if ln.startswith("pacing:")), None),
        "history": history, "log_tail": log_tail[-25:],
        "supervisor_tail": tail_lines(RUNS / ("%s_supervisor.log" % exp), 8),
        "live": live, "live_series": list(_LIVE["series"]), "jobs": jobs,
        "checkpoints": checkpoint_status(exp_dir),
        "preflight": _preflight_summary(),
        "safety": _safety(),
    }


def _preflight_summary() -> dict:
    p = ROOT / "reports" / "real_s1_a2" / "preflight_status.json"
    if not p.exists():
        return {"ready": False, "note": "run scripts/real_s1_preflight_report.py"}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"ready": False}


def _safety() -> dict:
    """Display-only copy of configs/gpu_safety.yaml (the trainer enforces it)."""
    try:
        sys.path.insert(0, str(ROOT))
        from ml.utils.gpu_safety import load_policy
        return load_policy().as_dict()
    except Exception:  # noqa: BLE001
        return {}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MARINeX Training Live</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1b1f24;--mut:#667085;--line:#e4e7ec;
--ok:#12805c;--warn:#b54708;--bad:#c01048;--info:#175cd3;--temp:#d9480f;--util:#3b5bdb}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8eb;
--mut:#98a2b3;--line:#2a2f3a;--ok:#32d583;--warn:#fdb022;--bad:#f97066;--info:#53b1fd;
--temp:#ff8a4c;--util:#7a9bff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0}.sub{color:var(--mut);font-size:12px}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:14px}
.pill{font-weight:700;padding:6px 12px;border-radius:999px;color:#fff;letter-spacing:.04em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.k{color:var(--mut);font-size:12px}.v{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.bar{height:10px;background:var(--line);border-radius:6px;overflow:hidden;margin-top:8px}
.bar>i{display:block;height:100%;background:var(--info);width:0;transition:width .6s}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:12px}
.scroll{overflow-x:auto}
pre{margin:0;font:12px/1.4 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word;
max-height:300px;overflow:auto;color:var(--fg)}
h2{font-size:13px;margin:0 0 8px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.05em}
svg text{fill:var(--mut);font-size:10px}.two{display:grid;grid-template-columns:1fr;gap:10px}
@media(min-width:900px){.two{grid-template-columns:1fr 1fr}}
.legend span{display:inline-block;margin-right:12px;font-size:12px;color:var(--mut)}
.legend b{display:inline-block;width:10px;height:3px;vertical-align:middle;margin-right:4px}
</style></head><body><main>
<header><div><h1 id="exp">MARINeX training</h1><div class="sub" id="upd">connecting…</div></div>
<div class="pill" id="pill" style="background:#667085">…</div></header>
<div class="grid">
 <div class="card"><div class="k">Epoch</div><div class="v" id="ep">–</div></div>
 <div class="card"><div class="k">Step in epoch</div><div class="v" id="st">–</div><div class="bar"><i id="stbar"></i></div></div>
 <div class="card"><div class="k">GPU temperature</div><div class="v" id="temp">–</div><div class="sub" id="tempsub"></div></div>
 <div class="card"><div class="k">GPU util / power</div><div class="v" id="util">–</div><div class="sub" id="vram"></div></div>
 <div class="card"><div class="k">Speed</div><div class="v" id="rate">–</div><div class="sub" id="eta"></div></div>
 <div class="card"><div class="k">Run progress</div><div class="v" id="runp">–</div><div class="bar"><i id="runbar"></i></div></div>
 <div class="card"><div class="k">Best checkpoint</div><div class="v" id="bestep" style="font-size:16px">–</div><div class="sub" id="bestsub"></div></div>
</div>
<div id="jobcards"></div>
<div class="card" style="margin-bottom:12px"><h2 id="charttitle">GPU · last 60 min</h2>
 <div class="legend"><span><b style="background:var(--temp)"></b>temp °C</span><span><b style="background:var(--util)"></b>util %</span>
 <span><b style="background:var(--bad)"></b>pause / resume thresholds</span><span>shaded = validation · hatched = cooling pause</span></div>
 <svg id="chart" viewBox="0 0 1000 220" width="100%" height="220" preserveAspectRatio="none"></svg></div>
<div class="card" style="margin-bottom:12px"><h2>Epochs</h2><div class="scroll"><table id="hist"><tr><td>no completed epochs yet</td></tr></table></div></div>
<div class="two">
 <div class="card"><h2>training.log</h2><pre id="log"></pre></div>
 <div class="card"><h2>Supervisor / process</h2><pre id="sup"></pre></div>
</div>
</main><script>
const COL={RUNNING:'var(--ok)',VALIDATING:'var(--info)',PAUSED_THERMAL:'var(--warn)',CHECKPOINTING:'var(--info)',
STALLED:'var(--bad)',FAILED:'var(--bad)',THERMAL_LATCH:'var(--bad)',RESUMING:'var(--warn)',COMPLETED:'var(--ok)',EARLY_STOPPED:'var(--ok)',
MEASURING:'var(--info)',IDLE:'#667085',TRAINING:'var(--ok)',COOLING:'var(--warn)',WAITING_COOLDOWN:'var(--warn)',
CHILD_EXIT_RECOVER:'var(--warn)',DONE:'var(--ok)',EXTRACTING:'var(--info)',EVALUATING:'var(--info)',EVAL_PENDING:'var(--warn)'};
const $=id=>document.getElementById(id);
const fmtS=s=>{if(s==null||!isFinite(s))return'–';s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);
return h?`${h}h ${m}m`:m?`${m}m ${s%60}s`:`${s}s`};
const f=(x,d=3)=>x==null||x===''?'–':(+x).toFixed(d);
let PAUSE=88,RESUME=80;
function chart(series,now){
 const W=1000,H=220,L=34,R=8,T=8,B=20,t0=now-3600;
 const X=t=>L+(t-t0)/3600*(W-L-R), Yt=v=>T+(1-(v-40)/65)*(H-T-B), Yu=v=>T+(1-v/100)*(H-T-B);
 let s='<defs><pattern id="h" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="3" height="6" fill="var(--warn)" opacity=".25"/></pattern></defs>';
 for(const v of [50,60,70,80,90,100]){const y=Yt(v);s+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="var(--line)"/><text x="2" y="${y+3}">${v}°</text>`;}
 for(let m=0;m<=60;m+=10){const x=X(t0+m*60);s+=`<text x="${x-10}" y="${H-5}">${m===60?'now':'-'+(60-m)+'m'}</text>`;}
 for(let i=0;i<series.length-1;i++){const a=series[i],b=series[i+1];if(b.t-a.t>30)continue;
  if(a.stage==='validation')s+=`<rect x="${X(a.t)}" y="${T}" width="${Math.max(1,X(b.t)-X(a.t))}" height="${H-T-B}" fill="var(--info)" opacity=".10"/>`;
  if(a.stage==='thermal_pause')s+=`<rect x="${X(a.t)}" y="${T}" width="${Math.max(1,X(b.t)-X(a.t))}" height="${H-T-B}" fill="url(#h)"/>`;}
 s+=`<line x1="${L}" x2="${W-R}" y1="${Yt(PAUSE)}" y2="${Yt(PAUSE)}" stroke="var(--bad)" stroke-dasharray="6 4"/>`;
 s+=`<line x1="${L}" x2="${W-R}" y1="${Yt(RESUME)}" y2="${Yt(RESUME)}" stroke="var(--bad)" stroke-dasharray="2 4" opacity=".7"/>`;
 const path=(key,Y)=>{let d='',prev=null;for(const p of series){if(p[key]==null){prev=null;continue}
  const c=(prev&&p.t-prev.t<30)?'L':'M';d+=`${c}${X(p.t).toFixed(1)},${Y(Math.max(key==='temp'?40:0,Math.min(key==='temp'?105:100,p[key]))).toFixed(1)}`;prev=p}return d};
 s+=`<path d="${path('util',Yu)}" fill="none" stroke="var(--util)" stroke-width="1.2" opacity=".6"/>`;
 s+=`<path d="${path('temp',Yt)}" fill="none" stroke="var(--temp)" stroke-width="2"/>`;
 $('chart').innerHTML=s;
}
async function tick(){
 let d;try{d=await (await fetch('/api/status',{cache:'no-store'})).json()}catch(e){$('upd').textContent='dashboard server unreachable';$('pill').textContent='NO SERVER';$('pill').style.background='var(--bad)';return}
 const m=/thermal_pause_c=([\d.]+).*thermal_resume_c=([\d.]+)/.exec(d.pacing||'');if(m){PAUSE=+m[1];RESUME=+m[2]}
 else if(d.safety&&d.safety.pause_c){PAUSE=+d.safety.pause_c;RESUME=+d.safety.resume_c}
 $('exp').textContent=d.experiment;document.title=`${d.state} · ${d.last&&d.last.temp!=null?d.last.temp+'°C · ':''}MARINeX`;
 $('pill').textContent=d.state;$('pill').style.background=COL[d.state]||'#667085';
 $('upd').textContent=`telemetry ${d.telemetry_age_s==null?'none':fmtS(d.telemetry_age_s)+' old'} · trainer pid ${d.train_pid??'–'} ${d.train_alive?'alive':'not running'} · supervisor ${d.supervisor_alive?'alive':'not running'} · ${new Date().toLocaleTimeString()}`;
 const idle=!d.train_alive, useLive=idle&&d.live;
 const L=useLive?Object.assign({stage:d.state==='MEASURING'?'measurement':'idle'},d.live):(d.last||{});
 if(useLive&&d.safety&&d.safety.pause_c){PAUSE=d.safety.pause_c;RESUME=d.safety.resume_c}
 const jc=$('jobcards'); jc.innerHTML='';
 (d.jobs||[]).forEach(J=>{
  const el=document.createElement('div'); el.className='card'; el.style.marginBottom='12px';
  const pct=J.total&&J.progress!=null?(100*J.progress/J.total).toFixed(1)+'%':'0';
  const sub=J.blobs_rows!=null?`blobs ${J.blobs_rows} rows · sanity ${J.sanity_ok===true?'OK':J.sanity_ok===false?'FAIL':'pending'} · eval json ${J.eval_summary?'yes':'no'}`:'';
  el.innerHTML=`<h2>Background · ${J.name||'job'}</h2><div class="v" style="font-size:16px">${J.status||'?'} · ${J.stage||''}</div>
  <div class="bar"><i style="width:${pct}"></i></div>
  <div class="sub">${J.progress!=null&&J.total?J.progress+' / '+J.total:''}${sub?' · '+sub:''}</div>
  <pre style="max-height:120px">${(J.tail||[]).join('\\n')}</pre>`; jc.appendChild(el);});
 const B=d.checkpoints||{}; const bm=B.best_metrics||{};
 $('bestep').textContent=bm.epoch!=null?('epoch '+bm.epoch+(bm.val_dice!=null?' · val dice '+(+bm.val_dice).toFixed(4):'')):'–';
 $('bestsub').textContent=(B.resume_available?'resume OK · ':'')+(B.files&&B.files['checkpoint_best.pt']?('best mtime '+new Date(B.files['checkpoint_best.pt'].mtime*1000).toLocaleString()):'');
 $('charttitle').textContent=useLive?'GPU · live (nvidia-smi) · since this page opened':'GPU · last 60 min';
 if(useLive){$('pill').textContent=d.state==='MEASURING'?'MEASURING':d.state;
  $('pill').style.background=COL[d.state]||'#667085';
  document.title=`${$('pill').textContent} · ${L.temp!=null?L.temp+'°C · ':''}MARINeX`}
 $('ep').textContent=d.track==='blob_feas'?(d.state==='EXTRACTING'?'extract':d.state==='EVALUATING'?'eval':'phase'):(d.epoch?`${d.epoch} / ${d.epochs_total||'?'}`:'–');
 const sp=d.steps_per_epoch,si=d.step_in_epoch;
 $('st').textContent=si!=null?`${si} / ${sp}`:'–';$('stbar').style.width=si!=null&&sp?(100*si/sp).toFixed(1)+'%':'0';
 $('temp').textContent=L.temp!=null?`${L.temp} °C`:'–';$('temp').style.color=L.temp>=PAUSE?'var(--bad)':L.temp>=PAUSE-4?'var(--warn)':'';
 $('tempsub').textContent=`pause ≥${PAUSE} · resume ≤${RESUME} · ${d.pause_samples_in_window} cooling samples in window`;
 $('util').textContent=L.util!=null?`${L.util}% · ${L.power!=null?Math.round(L.power)+' W':'–'}`:'–';
 $('vram').textContent=L.vram!=null?`VRAM ${L.vram}/${L.vram_total} MiB · clk ${L.sm_clock||'–'} · fan ${L.fan||'n/a'} · ${L.stage||d.state}`:'';
 const spm=d.track==='blob_feas'?(d.scenes_per_min||(d.steps_per_sec?d.steps_per_sec*60:null)):(d.steps_per_sec?d.steps_per_sec*60:null);
 $('rate').textContent=spm!=null?(`${spm.toFixed(1)} `+(d.track==='blob_feas'?'scenes/min':'steps/min')):'–';
 let eta='';
 if(d.eta_epoch_train_s)eta=`train ~${fmtS(d.eta_epoch_train_s)} then VAL`;
 if(d.track==='sos_vv'&&d.eta_epoch_wall_s)eta+=(eta?' · ':'')+`wall ~${fmtS(d.eta_epoch_wall_s)} (avg epoch)`;
 if(!eta)eta=d.state==='VALIDATING'?'validating (386 scenes)…':((d.state==='PAUSED_THERMAL'||d.state==='COOLING')?'thermal pause…':'');
 $('eta').textContent=eta;
 const doneEp=d.history.length,tot=d.epochs_total||0,frac=tot?(doneEp+(si&&sp?si/sp:0))/tot:0;
 $('runp').textContent=`${doneEp} / ${tot||'?'} epochs`;$('runbar').style.width=(100*frac).toFixed(1)+'%';
 chart(useLive?d.live_series:d.series,d.now);
 if(d.history.length){const cols=['epoch','train_loss','train_dice','val_loss','val_dice','val_iou','val_precision','val_recall','epoch_seconds','gpu_temp_c'];
  let h='<tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr>';
  for(const r of d.history)h+='<tr>'+cols.map(c=>`<td>${c==='epoch'?r[c]:c==='epoch_seconds'?fmtS(+r[c]):c==='gpu_temp_c'?(r[c]||'–'):f(r[c],4)}</td>`).join('')+'</tr>';
  $('hist').innerHTML=h}
 const lg=$('log'),atBottom=lg.scrollTop+lg.clientHeight>=lg.scrollHeight-8;lg.textContent=d.log_tail.join('\n');if(atBottom)lg.scrollTop=lg.scrollHeight;
 $('sup').textContent=(d.supervisor_tail.join('\n')||'(no supervisor log)')+(d.thermal_log.length?'\n\nrecent thermal:\n'+d.thermal_log.join('\n'):'')+(d.pacing?'\n\n'+d.pacing:'');
}
tick();setInterval(tick,3000);
</script></body></html>"""


def make_handler(status_fn):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.split("?")[0] == "/api/status":
                try:
                    body = json.dumps(status_fn(), default=str).encode()
                    self._send(200, body, "application/json")
                except Exception as exc:  # noqa: BLE001
                    self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *a):  # quiet
            pass
    return H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--track", choices=("real_s1", "sos_vv", "blob_feas"), default="real_s1",
                    help="real_s1 (default), sos_vv Phase 0.9, or blob_feas (_blob_feas)")
    ap.add_argument("--experiment", default="", help="run id (default: most recently active)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if args.track == "blob_feas":
        label = "blob_feasibility"
        status_fn = status_blob_feas
    elif args.track == "sos_vv":
        if not SOS_VV_DIR.is_dir():
            raise SystemExit("no SOS run at %s" % SOS_VV_DIR)
        label = "sos_vv_baseline_seed42"
        status_fn = status_sos_vv
    else:
        exp = args.experiment or latest_experiment()
        if not (RUNS / exp).is_dir():
            raise SystemExit("no such run: %s" % (RUNS / exp))
        label = exp
        status_fn = lambda: status(exp)  # noqa: E731
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(status_fn))
    print("MARINeX dashboard for %s -> http://127.0.0.1:%d/" % (label, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
