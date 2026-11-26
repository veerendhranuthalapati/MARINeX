"""Download three smallest pilot granules into staging/real_s1_v2 (no mask generation)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root


def main() -> int:
    import shutil

    ensure_v2_staging_layout()
    staging = v2_staging_root()
    catalog_dir = staging / "asf" / "catalog"
    catalogs = sorted(catalog_dir.glob("pilot_catalog_*.json"), reverse=True)
    if not catalogs:
        print("No pilot catalog — run ml_v2_asf_pilot_acquire.py first", file=sys.stderr)
        return 1

    cat = json.loads(catalogs[0].read_text(encoding="utf-8"))
    selected = sorted(
        [g for g in cat.get("selected", []) if g.get("granule_name") and g.get("bytes")],
        key=lambda g: int(g.get("bytes") or 0),
    )[:3]

    from app.core.config import settings
    from app.services.external_data.earthdata_auth import auth_configured

    import os

    root = Path(os.environ.get("MARINEX_DATA_ROOT", Path.home() / "marinex_data"))
    disk = shutil.disk_usage(root.anchor)
    free_gb = disk.free / (1024**3)

    results = []
    if not auth_configured():
        for g in selected:
            results.append({"granule_name": g["granule_name"], "status": "NO_AUTH", "bytes": g.get("bytes")})
    else:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "ml_v2_asf_pilot_acquire", ROOT / "scripts" / "ml_v2_asf_pilot_acquire.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader
        spec.loader.exec_module(mod)
        optional_download = mod.optional_download

        gran_dir = staging / "asf" / "granules"
        max_bytes = int(2 * 1024 * 1024 * 1024)  # 2 GB cap per granule
        for g in selected:
            r = optional_download(g, max_bytes=max_bytes, staging_granule_dir=gran_dir)
            r["bytes"] = g.get("bytes")
            r["failure_class"] = _classify(r)
            results.append(r)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disk_free_gb": round(free_gb, 2),
        "granules_attempted": len(results),
        "downloads": results,
        "complete": sum(1 for r in results if r.get("status") == "COMPLETE"),
    }
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = staging / "reports" / f"ASF_DOWNLOAD3_{ts}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(path)
    return 0


def _classify(r: dict) -> str:
    st = r.get("status")
    if st == "COMPLETE":
        return "ok"
    if st == "SKIPPED_TOO_LARGE":
        return "local_size_cap"
    if st == "NO_AUTH":
        return "earthdata_auth"
    if st == "FAILED":
        err = (r.get("error") or "").lower()
        if "auth" in err or "401" in err or "403" in err:
            return "earthdata_auth"
        if "network" in err or "timeout" in err:
            return "network"
        return "http_or_storage"
    return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
