"""C0 launch attempt registry (max 3 total; no auto-restart after consumed)."""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

REGISTRY = Path("reports/post_audit_training/c0_launch_attempts.json")
SINGLE_RETRY_AUTH_GLOB = "reports/post_audit_training/c0_single_retry_authorization_*.json"
MAX_ATTEMPTS = 3


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_registry(repo: Path) -> dict:
    p = repo / REGISTRY
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "schema_version": "c0_launch_attempts_v1",
        "max_attempts": MAX_ATTEMPTS,
        "attempts": [],
        "auto_restart_disabled": False,
        "note": "Three total starts: prelaunch failure, failed trainer, one clean retry",
    }


def save_registry(repo: Path, reg: dict) -> None:
    p = repo / REGISTRY
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    tmp.replace(p)


def record_attempt(
    repo: Path,
    *,
    kind: str,
    outcome: str,
    detail: Dict[str, Any] | None = None,
) -> dict:
    reg = load_registry(repo)
    n = len(reg.get("attempts") or [])
    remaining = attempts_remaining(repo)
    if outcome == "started" and remaining <= 0:
        raise RuntimeError("C0 attempt budget exhausted (%d/%d)" % (n, MAX_ATTEMPTS))
    entry = {
        "n": n + 1,
        "kind": kind,
        "outcome": outcome,
        "utc": utcnow(),
        "detail": detail or {},
    }
    reg.setdefault("attempts", []).append(entry)
    reg["attempts_used"] = len(reg["attempts"])
    reg["attempts_remaining"] = max(0, MAX_ATTEMPTS - len(reg["attempts"]))
    if len(reg["attempts"]) >= MAX_ATTEMPTS:
        reg["auto_restart_disabled"] = True
    save_registry(repo, reg)
    return reg


def attempts_remaining(repo: Path) -> int:
    reg = load_registry(repo)
    base = max(0, MAX_ATTEMPTS - len(reg.get("attempts") or []))
    if base > 0:
        return base
    auth = load_single_retry_auth(repo)
    if (auth and auth.get("attempt_number") == len(reg.get("attempts") or []) + 1
            and auth.get("run_id") == "2026-12-02_control_pw_auto_seed42"
            and auth.get("scope") == "one_supervised_new_start_only"
            and auth.get("authorization_quote")):
        return 1
    return 0


def reserve_attempt(repo: Path, *, command: list) -> int:
    """Durably consume this start BEFORE creating a child; caller owns supervisor lock."""
    if attempts_remaining(repo) <= 0:
        raise RuntimeError("C0 attempt budget exhausted")
    reg = load_registry(repo)
    n = len(reg.get("attempts") or []) + 1
    reg.setdefault("attempts", []).append({
        "n": n, "kind": "gpu_trainer", "outcome": "reserved", "utc": utcnow(),
        "detail": {"command": command, "authorization": load_single_retry_auth(repo)},
    })
    reg.update(attempts_used=n, attempts_remaining=0, auto_restart_disabled=True,
               single_retry_consumed=True)
    save_registry(repo, reg)
    return n


def update_attempt(repo: Path, n: int, *, outcome: str, **details) -> None:
    reg = load_registry(repo)
    entry = next(a for a in reg["attempts"] if a["n"] == n)
    entry["outcome"] = outcome
    entry["updated_utc"] = utcnow()
    entry.setdefault("detail", {}).update(details)
    save_registry(repo, reg)


def load_single_retry_auth(repo: Path) -> dict | None:
    paths = sorted((repo / "reports/post_audit_training").glob("c0_single_retry_authorization_*.json"))
    return json.loads(paths[-1].read_text(encoding="utf-8")) if paths else None


def consume_single_retry(repo: Path) -> None:
    reg = load_registry(repo)
    if load_single_retry_auth(repo):
        reg["single_retry_consumed"] = True
        reg["attempts_remaining"] = 0
        save_registry(repo, reg)


def _safe_child(run_dir: Path, name: str) -> Optional[Path]:
    run_dir = run_dir.resolve()
    child = (run_dir / name).resolve()
    try:
        child.relative_to(run_dir)
    except ValueError:
        return None
    if child.is_symlink():
        return None
    if not str(child).startswith(str(run_dir)):
        return None
    return child


def archive_failed_run(
    repo: Path,
    run_id: str,
    *,
    snapshot_name: str,
    experiments_root: Path = Path("experiments/runs"),
) -> Path:
    """Copy current run tree into failed_attempts/<name>/ (additive; never deletes source)."""
    run_dir = (repo / experiments_root / run_id).resolve()
    dest = run_dir / "failed_attempts" / snapshot_name
    dest.mkdir(parents=True, exist_ok=False)
    for child in run_dir.iterdir():
        if child.name == "failed_attempts":
            continue
        target = dest / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)
    meta = {
        "archived_utc": utcnow(),
        "snapshot": snapshot_name,
        "run_id": run_id,
        "paths": [
            str(p.relative_to(run_dir)).replace("\\", "/") for p in dest.rglob("*") if p.is_file()
        ],
    }
    (dest / "ARCHIVE_MANIFEST.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest


ACTIVE_RELOCATABLE: Iterable[str] = (
    "logs",
    "checkpoints",
    "config.yaml",
    "heartbeat.json",
    "supervisor.log",
    "supervisor_state.json",
    "supervisor.pid",
    "val_epoch_subset.json",
    "history.csv",
    "dataset_manifest_hash.txt",
    "split_hash.txt",
    "git_commit.txt",
    "git_status_at_create.txt",
    "git_diff_at_create.patch",
    "expected_sampling.json",
)


def relocate_active_tree_into_snapshot(run_dir: Path, snapshot_name: str) -> Path:
    """Move only verified top-level run artifacts into failed_attempts/<snapshot>/ (no rmtree)."""
    run_dir = run_dir.resolve()
    archive_root = run_dir / "failed_attempts" / snapshot_name
    if (archive_root / "ARCHIVE_MANIFEST.json").is_file():
        return archive_root
    archive_root.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for name in ACTIVE_RELOCATABLE:
        for pat in (name,) if "." in name or name in ("logs", "checkpoints") else (name,):
            child = _safe_child(run_dir, pat)
            if child is None or not child.exists():
                continue
            if pat == "checkpoints":
                for ck in child.glob("*.pt"):
                    pass
            dest = archive_root / child.name
            if dest.exists():
                continue
            shutil.move(str(child), str(dest))
            moved.append(child.name)
    for p in run_dir.glob("attempt_*.spawn.json"):
        dest = archive_root / p.name
        if not dest.exists():
            shutil.move(str(p), str(dest))
            moved.append(p.name)
    for p in run_dir.glob("attempt_*.pid"):
        dest = archive_root / p.name
        if not dest.exists():
            shutil.move(str(p), str(dest))
            moved.append(p.name)
    meta = {
        "relocated_utc": utcnow(),
        "snapshot": snapshot_name,
        "moved": sorted(set(moved)),
        "note": "move-only; checkpoints never deleted in place",
    }
    (archive_root / "ARCHIVE_MANIFEST.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return archive_root
