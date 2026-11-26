"""Manual clear of thermal emergency latch — never called by training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.utils.gpu_safety import clear_emergency_latch, is_emergency_latched, read_emergency_latch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorize", required=True, help="Manual reauthorisation note (required)")
    args = ap.parse_args()
    if not is_emergency_latched():
        print("No latch present.")
        return 0
    print("Current latch:", read_emergency_latch())
    clear_emergency_latch(manual_authorization=args.authorize)
    print("Latch cleared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
