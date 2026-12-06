"""Supervisor thermal qualification + scoped emergency-latch clear for one C0 launch."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from ml.utils.gpu_safety import (
    LATCH_PATH,
    clear_emergency_latch,
    is_emergency_latched,
    read_emergency_latch,
)

QUAL_FILENAME = "c0_thermal_qualification.json"
LATCH_ARCHIVE_DIR = Path("artifacts/ml_v2/thermal_emergency_latch_history")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def archive_latch(repo: Path, *, tag: str) -> Optional[Path]:
    if not is_emergency_latched():
        return None
    (repo / LATCH_ARCHIVE_DIR).mkdir(parents=True, exist_ok=True)
    payload = read_emergency_latch() or {}
    dest = repo / LATCH_ARCHIVE_DIR / ("%s_%s.json" % (tag, utcnow().replace(":", "").replace("+", "Z")))
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    shutil.copy2(LATCH_PATH, dest.with_suffix(".latch_copy.json"))
    return dest


def write_qualification(
    run_dir: Path,
    *,
    attempt_n: int,
    supervisor_pid: int,
    stable_seconds: float,
    final_temp_c: float,
    authorization: str,
    train_entry_sha256: str,
    latch_archive: Optional[Path],
) -> Path:
    path = run_dir / "logs" / QUAL_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": "c0_thermal_qualification_v1",
        "qualified_utc": utcnow(),
        "attempt_n": attempt_n,
        "supervisor_pid": supervisor_pid,
        "stable_s": stable_seconds,
        "final_temp_c": final_temp_c,
        "authorization": authorization,
        "train_entry_sha256": train_entry_sha256,
        "latch_archived_path": str(latch_archive).replace("\\", "/") if latch_archive else None,
        "latch_was_present": latch_archive is not None,
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def qualify_after_stable_cool(
    repo: Path,
    run_dir: Path,
    *,
    attempt_n: int,
    supervisor_pid: int,
    stable_seconds: float,
    final_temp_c: float,
    authorization: str,
    train_entry_sha256: str,
) -> Path:
    arch = archive_latch(repo, tag="attempt_%d" % attempt_n)
    if arch is not None:
        clear_emergency_latch(manual_authorization=authorization)
    return write_qualification(
        run_dir,
        attempt_n=attempt_n,
        supervisor_pid=supervisor_pid,
        stable_seconds=stable_seconds,
        final_temp_c=final_temp_c,
        authorization=authorization,
        train_entry_sha256=train_entry_sha256,
        latch_archive=arch,
    )


def require_supervisor_qualification(
    qual_path: Path,
    *,
    expected_train_sha256: str,
    expected_attempt: Optional[int] = None,
    expected_supervisor: Optional[int] = None,
) -> Dict[str, Any]:
    from ml.training.retrain_runtime import process_info
    from ml.utils.gpu_safety import load_policy, read_gpu_temp_once

    if is_emergency_latched():
        raise SystemExit("thermal emergency latch is active; current qualification is invalid")
    if not qual_path.is_file():
        if is_emergency_latched():
            raise SystemExit(
                "thermal emergency latch active and no %s — supervisor must cool+qualify first"
                % QUAL_FILENAME
            )
        raise SystemExit("campaign_v2: missing %s (supervisor pre-launch qualification required)" % qual_path)
    doc = json.loads(qual_path.read_text(encoding="utf-8"))
    got = str(doc.get("train_entry_sha256") or "").lower()
    if not got or got != expected_train_sha256.lower():
        raise SystemExit("qualification train_entry_sha256 mismatch")
    if expected_attempt is not None and int(doc.get("attempt_n", -1)) != int(expected_attempt):
        raise SystemExit("qualification attempt_n mismatch")
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(doc["qualified_utc"])).total_seconds()
    if not 0 <= age <= 120:
        raise SystemExit("thermal qualification stale or from the future")
    pol = load_policy()
    if float(doc.get("stable_s", 0)) < pol.launch_stable_s or float(doc.get("final_temp_c", 999)) > pol.resume_c:
        raise SystemExit("thermal qualification did not meet the cooling policy")
    if expected_supervisor is not None:
        if int(doc.get("supervisor_pid", -1)) != expected_supervisor:
            raise SystemExit("thermal qualification supervisor mismatch")
        owner = process_info(expected_supervisor)
        if not owner or "post_audit_c0_supervisor.py" not in (owner.get("command") or ""):
            raise SystemExit("thermal qualification supervisor is not running")
    temp = read_gpu_temp_once()
    if temp is None or temp > pol.resume_c:
        raise SystemExit("GPU no longer satisfies the launch temperature")
    return doc
