"""OSCAR Harmony diagnostic — conservative subset + PO.DAAC note."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT))

from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root
from app.core.config import settings


def main() -> int:
    ensure_v2_staging_layout()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "collection_id": settings.NASA_OSCAR_COLLECTION_ID,
        "harmony_request_conservative": {
            "bbox": [-118.6, 33.4, -118.0, 33.9],
            "time": "2024-08-15T00:00:00Z",
            "variables": ["u", "v"],
            "format": "application/netcdf",
        },
        "previous_error": "75 percent maximum errors exceeded",
        "attempts": [],
        "podaac_fallback": {
            "dataset_page": "https://podaac.jpl.nasa.gov/dataset/OSCAR_L4_OC_NRT_V2.0",
            "note": "Use PO.DAAC Drive or direct OPeNDAP if Harmony subset keeps failing",
        },
    }

    from app.services.external_data.earthdata_auth import auth_configured

    if not auth_configured():
        report["status"] = "EARTHDATA_AUTH_REQUIRED"
    else:
        from datetime import datetime as dt

        from app.services.external_data.harmony_service import submit_oscar_subset

        when = dt.fromisoformat("2024-08-15T00:00:00+00:00")
        try:
            r = submit_oscar_subset(
                west=-118.6,
                south=33.4,
                east=-118.0,
                north=33.9,
                time_start=when,
                variables=["u", "v"],
            )
            report["attempts"].append({"status": "OK", "result": r})
            report["status"] = "OK"
        except Exception as e:
            report["attempts"].append({"status": "FAILED", "error": str(e)})
            report["status"] = "FAILED"

    out = v2_staging_root() / "reports" / f"OSCAR_DIAGNOSTIC_{ts}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ROOT / "artifacts" / "ml_v2" / "OSCAR_DIAGNOSTIC.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
