"""Small OSCAR/Harmony subset + drift-model compatibility notes (staging only)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT))

from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=33.7)
    ap.add_argument("--lon", type=float, default=-118.2)
    ap.add_argument("--when", default="2024-06-01T12:00:00Z")
    ap.add_argument("--dry-run", action="store_true", help="Skip Harmony fetch; record request only")
    args = ap.parse_args()

    ensure_v2_staging_layout()
    staging = v2_staging_root()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    when = datetime.fromisoformat(args.when.replace("Z", "+00:00"))

    result: dict = {
        "requested": {"lat": args.lat, "lon": args.lon, "when": args.when},
        "dataset": "OSCAR_L4_OC_NRT_V2.0",
        "doi": "10.5067/OSCAR-25N20",
        "dry_run": args.dry_run,
    }

    if not args.dry_run:
        from app.services.external_data.earthdata_auth import auth_configured
        from app.services.external_data.oscar_service import fetch_point_currents

        if not auth_configured():
            result["status"] = "EARTHDATA_AUTH_REQUIRED"
        else:
            try:
                currents = fetch_point_currents(args.lat, args.lon, when)
                result["status"] = "OK"
                result["point_currents"] = currents
                result["drift_compatibility"] = {
                    "lagsrangian_monte_carlo": "compatible as environmental u/v overlay",
                    "units_expected_mps": True,
                    "resolution_deg": 0.25,
                    "not_used_for_unet": True,
                }
            except Exception as e:
                result["status"] = "FAILED"
                result["error"] = str(e)
    else:
        result["status"] = "DRY_RUN"

    out = staging / "oscar" / "metadata" / f"pilot_{ts}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = staging / "reports" / f"OSCAR_PILOT_{ts}.md"
    report.write_text(
        "\n".join(
            [
                "# OSCAR pilot",
                "",
                f"- status: **{result.get('status')}**",
                f"- artifact: `{out}`",
                "",
                "OSCAR currents feed drift environmental layer only; not U-Net features.",
            ]
        ),
        encoding="utf-8",
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
