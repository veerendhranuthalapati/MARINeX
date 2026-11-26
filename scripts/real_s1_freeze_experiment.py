"""Freeze a finished REAL_S1 experiment: sha256 manifest + read-only files.

    python scripts/real_s1_freeze_experiment.py --experiment full_20261105_slow_seed42
    python scripts/real_s1_freeze_experiment.py --experiment full_20261105_slow_seed42 --verify

Never modifies file contents. Writes the integrity manifest OUTSIDE the
experiment dir (experiments/real_s1/<id>.integrity.json) so the frozen
directory itself stays byte-identical. ``--verify`` re-hashes and fails on any
difference (use before every comparison against the baseline).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "experiments" / "real_s1"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    d = EXP_ROOT / args.experiment
    if not d.is_dir():
        raise SystemExit("no such experiment dir: %s" % d)
    if not (d / "logs" / "training.log").exists() or "DONE in" not in \
            (d / "logs" / "training.log").read_text(encoding="utf-8", errors="replace"):
        raise SystemExit("refusing: %s has no DONE marker (not finished)" % d)
    man_path = EXP_ROOT / (args.experiment + ".integrity.json")
    files = sorted(p for p in d.rglob("*") if p.is_file())
    cur = {p.relative_to(d).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    if args.verify:
        ref = json.loads(man_path.read_text(encoding="utf-8"))["files"]
        bad = sorted(set(ref) ^ set(cur)) + sorted(k for k in ref if k in cur and ref[k] != cur[k])
        if bad:
            print("INTEGRITY FAIL:", bad)
            return 1
        print("integrity OK: %d files unchanged" % len(cur))
        return 0
    for p in files:
        os.chmod(p, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    man = {"experiment": args.experiment, "frozen_at": datetime.now(timezone.utc).isoformat(),
           "read_only": True, "files": cur}
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("frozen %d files (read-only); manifest -> %s" % (len(cur), man_path))
    for k, v in cur.items():
        print("  %-40s %12d  %s" % (k, v["bytes"], v["sha256"][:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
