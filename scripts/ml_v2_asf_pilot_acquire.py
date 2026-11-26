"""
ASF Sentinel-1 pilot catalogue + optional downloads into REAL_S1_V2 staging.

Does NOT modify REAL_S1_V1 or training splits. Unlabeled granules only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from ml.data.v2.registry import append_registry_rows, row_from_asf_granule
from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root

# Maritime diversity probes (label in metadata only; no invented spill labels)
PILOT_REGIONS: List[Dict[str, Any]] = [
    {"id": "gulf_mexico", "west": -97.5, "south": 26.0, "east": -87.0, "north": 30.5},
    {"id": "north_sea", "west": 2.0, "south": 54.0, "east": 8.0, "north": 58.0},
    {"id": "arabian_sea", "west": 60.0, "south": 18.0, "east": 72.0, "north": 24.0},
    {"id": "mediterranean", "west": 12.0, "south": 35.0, "east": 20.0, "north": 42.0},
    {"id": "brazil_offshore", "west": -48.0, "south": -28.0, "east": -38.0, "north": -22.0},
    {"id": "west_africa", "west": 2.0, "south": 2.0, "east": 12.0, "north": 8.0},
    {"id": "south_china_sea", "west": 108.0, "south": 14.0, "east": 118.0, "north": 22.0},
    {"id": "huntington_beach", "west": -118.5, "south": 33.4, "east": -117.5, "north": 34.2},
]


def _select_diverse(catalog: List[Dict[str, Any]], target: int) -> List[Dict[str, Any]]:
    """Pick up to `target` granules, preferring new regions and polarization diversity."""
    chosen: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    pol_counts: Dict[str, int] = {}
    region_counts: Dict[str, int] = {}

    def score(item: Dict[str, Any]) -> tuple:
        region = item.get("region_id", "")
        pol = str(item.get("polarization") or "")
        return (
            region_counts.get(region, 0),
            pol_counts.get(pol, 0),
            item.get("bytes") or 0,
        )

    pool = sorted(catalog, key=score)
    for item in pool:
        gn = str(item.get("granule_name") or "")
        if not gn or gn in seen:
            continue
        seen.add(gn)
        chosen.append(item)
        region_counts[item.get("region_id", "")] = region_counts.get(item.get("region_id", ""), 0) + 1
        pol = str(item.get("polarization") or "")
        pol_counts[pol] = pol_counts.get(pol, 0) + 1
        if len(chosen) >= target:
            break
    return chosen


def search_catalog(start: str, end: str, per_region: int) -> List[Dict[str, Any]]:
    from app.services.external_data.asf_service import search_sentinel1

    all_items: List[Dict[str, Any]] = []
    for reg in PILOT_REGIONS:
        try:
            res = search_sentinel1(
                west=reg["west"],
                south=reg["south"],
                east=reg["east"],
                north=reg["north"],
                start=start,
                end=end,
                beam_mode=["IW"],
                processing_level="GRD_HD",
                max_results=per_region,
            )
            for item in res.get("results", []):
                item = dict(item)
                item["region_id"] = reg["id"]
                all_items.append(item)
        except Exception as e:
            all_items.append(
                {
                    "granule_name": None,
                    "region_id": reg["id"],
                    "error": str(e),
                }
            )
    return all_items


def optional_download(
    granule: Dict[str, Any],
    *,
    max_bytes: int,
    staging_granule_dir: Path,
) -> Dict[str, Any]:
    import hashlib

    from app.core.config import settings
    from app.services.external_data.earthdata_auth import auth_configured

    out: Dict[str, Any] = {"granule_name": granule.get("granule_name"), "status": "SKIPPED"}
    if not auth_configured():
        out["status"] = "NO_AUTH"
        return out
    predicted = granule.get("bytes") or 0
    if predicted and int(predicted) > max_bytes:
        out["status"] = "SKIPPED_TOO_LARGE"
        out["bytes"] = predicted
        return out

    import asf_search as asf

    session = asf.ASFSession().auth_with_creds(
        settings.EARTHDATA_USERNAME,
        settings.EARTHDATA_PASSWORD,
    )
    name = str(granule["granule_name"])
    results = asf.granule_search(name)
    if not results:
        out["status"] = "NOT_FOUND"
        return out
    dest = staging_granule_dir / name.replace("/", "_")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        paths = results[0].download(path=str(dest), session=session)
        local = None
        for candidate in paths or []:
            pc = Path(candidate)
            if pc.is_file() and pc.suffix.lower() in {".zip", ".tiff", ".tif"}:
                local = pc
                break
        if local is None and paths:
            out["status"] = "FAILED"
            out["error"] = f"No product file in download result (only metadata?): {[str(p) for p in paths]}"
            return out
        if not local or not local.is_file():
            out["status"] = "FAILED"
            out["error"] = out.get("error") or "empty download result"
            return out
        if local.stat().st_size > max_bytes:
            out["status"] = "DOWNLOADED_BUT_OVER_LIMIT"
            out["local_path"] = str(local)
            return out
        h = hashlib.sha256()
        with local.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        out.update(
            {
                "status": "COMPLETE",
                "local_path": str(local),
                "sha256": h.hexdigest(),
                "file_size_bytes": local.stat().st_size,
            }
        )
    except Exception as e:
        out["status"] = "FAILED"
        out["error"] = str(e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--per-region", type=int, default=4)
    ap.add_argument("--target", type=int, default=18)
    ap.add_argument("--download", type=int, default=0, help="Download at most N selected granules")
    ap.add_argument("--max-mb", type=int, default=800, help="Per-granule download size cap")
    args = ap.parse_args()

    ensure_v2_staging_layout()
    staging = v2_staging_root()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    raw_catalog = search_catalog(args.start, args.end, args.per_region)
    valid = [g for g in raw_catalog if g.get("granule_name")]
    selected = _select_diverse(valid, args.target)

    download_results: List[Dict[str, Any]] = []
    granule_dir = staging / "asf" / "granules"
    max_bytes = int(args.max_mb) * 1024 * 1024
    for g in selected[: max(0, args.download)]:
        download_results.append(
            optional_download(g, max_bytes=max_bytes, staging_granule_dir=granule_dir)
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query": {"start": args.start, "end": args.end, "per_region": args.per_region},
        "regions": [r["id"] for r in PILOT_REGIONS],
        "catalog_hits": len(valid),
        "catalog_errors": len(raw_catalog) - len(valid),
        "selected_count": len(selected),
        "selected": selected,
        "downloads": download_results,
        "staging_root": str(staging),
        "label_status": "UNLABELED — not training-ready",
    }

    catalog_path = staging / "asf" / "catalog" / f"pilot_catalog_{ts}.json"
    catalog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    registry_path = staging / "registry" / "asf_pilot_samples.csv"
    rows = []
    dl_by_name = {d["granule_name"]: d for d in download_results if d.get("granule_name")}
    for g in selected:
        dl = dl_by_name.get(g.get("granule_name"))
        local = dl.get("local_path") if dl else None
        rows.append(row_from_asf_granule(g, local_path=local))
    append_registry_rows(registry_path, rows)

    summary = staging / "reports" / f"ASF_PILOT_{ts}.md"
    n_dl = sum(1 for d in download_results if d.get("status") == "COMPLETE")
    summary.write_text(
        "\n".join(
            [
                "# ASF S1 pilot acquisition",
                "",
                f"- catalog JSON: `{catalog_path}`",
                f"- registry CSV: `{registry_path}`",
                f"- ASF hits (valid granules): **{len(valid)}**",
                f"- selected for staging list: **{len(selected)}**",
                f"- downloads complete: **{n_dl}** (cap {args.max_mb} MB each)",
                "",
                "## Policy",
                "",
                "- Staging only; no masks; no merge into REAL_S1_V1.",
                "- Oil/look-alike/clean labels must come from annotation workflow.",
            ]
        ),
        encoding="utf-8",
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
