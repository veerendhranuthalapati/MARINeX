#!/usr/bin/env python3
"""Ingest and validate AIS CSV exports into a normalized MARINeX CSV."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.ais.ingestion import ingest_ais_csv  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="MARINeX AIS CSV ingestion")
    p.add_argument("--input", required=True, help="Source AIS CSV path")
    p.add_argument("--source-name", required=True, help="Provenance label")
    p.add_argument("--output", help="Normalized output CSV path")
    p.add_argument("--report", help="Write JSON ingestion report to this path")
    p.add_argument("--bbox", nargs=4, type=float, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    p.add_argument("--start", help="ISO start time UTC filter")
    p.add_argument("--end", help="ISO end time UTC filter")
    args = p.parse_args()

    start = datetime.fromisoformat(args.start.replace("Z", "+00:00")) if args.start else None
    end = datetime.fromisoformat(args.end.replace("Z", "+00:00")) if args.end else None
    out = Path(args.output) if args.output else None

    report = ingest_ais_csv(
        Path(args.input),
        source_name=args.source_name,
        output_path=out,
        start_time=start,
        end_time=end,
        bbox=list(args.bbox) if args.bbox else None,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0 if report.missing_columns == [] or report.accepted > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())