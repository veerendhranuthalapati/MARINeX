"""Regenerate preflight_results.json from on-disk evidence (stdout JSON summary)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.training.post_audit_preflight import atomic_write_preflight, build_preflight  # noqa: E402


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-pytest", action="store_true", help="run ml/tests before recording G04")
    args = ap.parse_args()
    payload = build_preflight(ROOT, run_pytest=args.run_pytest)
    path = atomic_write_preflight(ROOT, payload)
    print(json.dumps({"written": str(path), "all_required_passed": payload["all_required_passed"]}, indent=2))
    return 0 if payload["all_required_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())