"""Approved reference checkpoint identity for post-audit preflight (G05)."""
from __future__ import annotations

from pathlib import Path

from ml.training.post_audit_campaign import sha256_file

RUN_ROOT = Path("experiments/real_s1")

A2_EXPERIMENT_ID = "20261105_a2_hardneg_seed42"
A2_CHECKPOINT_SHA = "e446c7dd9e48c287fab629395c4deae08c5045544214bcd672eafc01232e96a2"
A2_REPORT_THRESHOLD = 0.92

R1_EXPERIMENT_ID = "v2_R1"
R1_CHECKPOINT_SHA = "bcdaeacc3460b182b329fdc7cb247ac514b178e4ff008bf46270343b5d85b607"
R1_REPORT_THRESHOLD = 0.91

WRONG_R1_EXPERIMENT = "full_20261105_slow_seed42"
WRONG_R1_CHECKPOINT_SHA = "3cf482044cd572c2f687f4e98a037e21e856be923c9c8446dc37851c1d90152d"


def checkpoint_path(experiment_id: str, name: str = "checkpoint_best.pt") -> Path:
    return RUN_ROOT / experiment_id / "checkpoints" / name


def verify_reference_checkpoint(experiment_id: str, expected_sha: str) -> dict:
    ck = checkpoint_path(experiment_id)
    if not ck.is_file():
        return {"ok": False, "reason": "checkpoint missing", "path": str(ck)}
    got = sha256_file(ck)
    return {
        "ok": got.lower() == expected_sha.lower(),
        "path": str(ck),
        "checkpoint_sha256": got,
        "expected_sha256": expected_sha,
    }