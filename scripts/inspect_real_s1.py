"""
Dataset inspection for REAL_S1_V1.
Writes artifacts/real_s1_inspection/dataset_summary.{json,csv} + sample panels.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import manifest_build, inspect

OUT = Path("artifacts/real_s1_inspection")

if __name__ == "__main__":
    rows = manifest_build.build_manifest_rows()
    summary = inspect.build_summary(rows)
    json_path = inspect.write_summary(summary, OUT)
    panels = {}
    try:
        panels = inspect.make_sample_panels(rows, OUT / "panels", limit_per_class=3)
    except Exception as exc:  # noqa: BLE001
        panels = {"panels": 0, "error": str(exc)}
    print("summary -> %s" % json_path)
    print("panels  : %s" % panels)
    for k, v in summary["classes"].items():
        print("  %-10s %d members" % (k, v))