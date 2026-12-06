"""Persisted GPU wall-time ledger for post-audit preflight (96h total, 8h preflight sublimit)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

LEDGER_PATH = Path("reports/post_audit_training/gpu_wall_ledger.json")
BUDGET_VERIFICATION_PATH = Path("reports/post_audit_training/time_budget_verification_2026-12-03.json")
BUDGET_WAIVER_GLOB = "reports/post_audit_training/budget_waiver_*.json"
TOTAL_BUDGET_S = 96 * 3600
PREFLIGHT_SUBLIMIT_S = 8 * 3600
MAX_RESUME_ATTEMPTS = 3
BACKOFF_S = 120


def _parse_iso(s: str) -> float | None:
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _load_ledger(repo: Path) -> dict:
    p = repo / LEDGER_PATH
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {
        "schema_version": "post_audit_gpu_ledger_v1",
        "total_budget_s": TOTAL_BUDGET_S,
        "preflight_sublimit_s": PREFLIGHT_SUBLIMIT_S,
        "sessions": [],
        "total_recorded_s": 0.0,
        "preflight_recorded_s": 0.0,
        "resume_attempts": {},
        "note": "Original sessions preserved; overlap/estimates may be superseded by Codex verification JSON",
    }


def _save_ledger(repo: Path, ledger: dict) -> None:
    p = repo / LEDGER_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    tmp.replace(p)


def load_active_budget_waiver(repo: Path) -> dict | None:
    """User-authorized waiver file(s); does not modify Codex verification."""
    waivers: List[dict] = []
    for p in sorted((repo / "reports/post_audit_training").glob("budget_waiver_*.json")):
        try:
            w = json.loads(p.read_text(encoding="utf-8"))
            if w.get("training_gpu_waived"):
                w["_path"] = str(p.relative_to(repo)).replace("\\", "/")
                waivers.append(w)
        except (json.JSONDecodeError, OSError):
            continue
    if not waivers:
        return None
    return waivers[-1]


def load_budget_verification(repo: Path) -> dict | None:
    p = repo / BUDGET_VERIFICATION_PATH
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def preflight_gpu_eligibility(repo: Path) -> Tuple[bool, dict]:
    """Codex verification when present; else ledger estimate (may overlap / be unverified)."""
    waiver = load_active_budget_waiver(repo)
    vf = load_budget_verification(repo)
    if waiver and waiver.get("preflight_gpu_sublimit_waived_for_scope"):
        return True, {
            "source": "user_budget_waiver",
            "waiver_path": waiver.get("_path"),
            "codex_preflight_exceeded": (vf or {}).get("preflight_limit_exceeded_even_at_lower_bound"),
        }
    if vf is not None:
        if vf.get("preflight_limit_exceeded_even_at_lower_bound") is True:
            eligible = False
        elif vf.get("preflight_gpu_eligible") is not None:
            eligible = bool(vf.get("preflight_gpu_eligible"))
        else:
            eligible = not bool(vf.get("training_eligible") is False)
        return eligible, {
            "source": "time_budget_verification_2026-12-03.json",
            "verified_lower_bound_s": vf.get("verified_conservative_lower_bound_seconds"),
            "preflight_limit_s": vf.get("preflight_limit_seconds"),
            "exact_campaign_remaining_s": vf.get("exact_campaign_remaining_seconds"),
            "decision": vf.get("decision"),
            "ledger_estimate_s": _load_ledger(repo).get("preflight_recorded_s"),
        }
    ledger = reconcile_ledger(repo)
    exhausted = bool(ledger.get("preflight_budget_exhausted"))
    return (not exhausted), {
        "source": "ledger_unverified_estimate",
        "preflight_recorded_s": ledger.get("preflight_recorded_s"),
        "remaining_preflight_s": ledger.get("remaining_preflight_s"),
        "warning": "ledger may double-count overlapping sessions",
    }


def reconcile_ledger(repo: Path) -> dict:
    ledger = _load_ledger(repo)
    total = 0.0
    pre = 0.0
    for s in ledger.get("sessions", []):
        dur = float(s.get("duration_s") or 0.0)
        if not dur and s.get("start_ts") and s.get("end_ts"):
            dur = max(0.0, float(s["end_ts"]) - float(s["start_ts"]))
            s["duration_s"] = round(dur, 1)
        total += dur
        if s.get("category") == "preflight":
            pre += dur
    ledger["total_recorded_s"] = round(total, 1)
    ledger["preflight_recorded_s"] = round(pre, 1)
    ledger["remaining_total_s"] = round(TOTAL_BUDGET_S - total, 1)
    ledger["remaining_preflight_s"] = round(PREFLIGHT_SUBLIMIT_S - pre, 1)
    ledger["total_budget_exhausted"] = total >= TOTAL_BUDGET_S
    ledger["preflight_budget_exhausted"] = pre >= PREFLIGHT_SUBLIMIT_S
    _save_ledger(repo, ledger)
    return ledger


def record_closed_session(
    repo: Path,
    *,
    start_utc: str,
    end_utc: str,
    command: str,
    category: str = "preflight",
) -> dict:
    ledger = _load_ledger(repo)
    st, en = _parse_iso(start_utc), _parse_iso(end_utc)
    dur = max(0.0, (en or 0) - (st or 0)) if st and en else 0.0
    session_id = "%s|%s|%s" % (start_utc, end_utc, command[:80])
    for existing in ledger.get("sessions", []):
        if existing.get("session_id") == session_id:
            return reconcile_ledger(repo)
    ledger.setdefault("sessions", []).append({
        "session_id": session_id,
        "command": command,
        "start_ts": st,
        "end_ts": en,
        "duration_s": round(dur, 1),
        "category": category,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "source": "record_closed_session",
    })
    _save_ledger(repo, ledger)
    return reconcile_ledger(repo)


def record_open_training_session(
    repo: Path,
    *,
    start_utc: str,
    command: str,
    run_id: str,
) -> dict:
    """Append an open GPU training interval (end filled when closed)."""
    ledger = _load_ledger(repo)
    sid = "open|%s|%s" % (run_id, start_utc)
    for s in ledger.get("sessions", []):
        if s.get("session_id") == sid or (
            s.get("run_id") == run_id and s.get("category") == "training" and not s.get("end_ts")
        ):
            return reconcile_ledger(repo)
    st = _parse_iso(start_utc)
    ledger.setdefault("sessions", []).append({
        "session_id": sid,
        "run_id": run_id,
        "command": command,
        "start_ts": st,
        "end_ts": None,
        "duration_s": None,
        "category": "training",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "source": "record_open_training_session",
    })
    _save_ledger(repo, ledger)
    return reconcile_ledger(repo)


def record_resume_attempt(repo: Path, job_key: str) -> Tuple[bool, dict]:
    ledger = reconcile_ledger(repo)
    attempts = ledger.setdefault("resume_attempts", {})
    n = int(attempts.get(job_key, 0)) + 1
    attempts[job_key] = n
    _save_ledger(repo, ledger)
    return n <= MAX_RESUME_ATTEMPTS, {"attempts": n, "max": MAX_RESUME_ATTEMPTS, "backoff_s": BACKOFF_S}


def budget_allows_preflight_gpu(repo: Path) -> tuple[bool, dict]:
    return preflight_gpu_eligibility(repo)


def budget_allows_training(repo: Path) -> tuple[bool, dict]:
    ledger = reconcile_ledger(repo)
    waiver = load_active_budget_waiver(repo)
    vf = load_budget_verification(repo)
    if waiver and waiver.get("training_gpu_waived"):
        return True, {
            "source": "user_budget_waiver",
            "waiver_path": waiver.get("_path"),
            "codex_training_eligible": (vf or {}).get("training_eligible"),
            "ledger_remaining_total_s_estimate": ledger.get("remaining_total_s"),
            "note": "Codex file unchanged; waiver is session-scoped",
        }
    if vf is not None:
        if vf.get("training_eligible") is False:
            return False, {
                "source": "codex_verification",
                "training_eligible": False,
                "exact_campaign_remaining_s": vf.get("exact_campaign_remaining_seconds"),
                "note": "ledger remaining_total_s is NOT verified exact remaining",
            }
    ok = not ledger.get("total_budget_exhausted") and ledger.get("remaining_total_s", 0) > 0
    return ok, {
        **ledger,
        "ledger_remaining_is_unverified_estimate": vf is not None,
    }