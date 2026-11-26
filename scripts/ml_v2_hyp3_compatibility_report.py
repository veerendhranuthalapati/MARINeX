"""
HyP3 RTC compatibility report vs frozen MARINeX U-Net input contract.

Read-only with respect to `ml/data/transforms.py` / production preprocessors.
Inspects local HyP3 GeoTIFF when present; always records static contract checklist.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root

MARINEX_CONTRACT = {
    "channels": "VV, VH, VV-VH (3 logical channels after preprocessor)",
    "preprocessor": "SARPreprocessor percentile clip (2, 98) per image",
    "training_pair_spec": "REAL_S1_V1: 2048x2048 float32 TIFF, 2 bands, sigma0 dB (spec)",
    "production_model": "models/best_model/marinex_unet_v1.pt",
    "hyp3_rtc_expected": "terrain-corrected gamma0/sigma0 GeoTIFF, multi-band, georeferenced",
}


def inspect_geotiff(path: Path) -> Dict[str, Any]:
    try:
        import rasterio
    except ImportError:
        return {"status": "rasterio_missing", "path": str(path)}

    out: Dict[str, Any] = {"path": str(path), "status": "ok"}
    with rasterio.open(path) as ds:
        out["crs"] = str(ds.crs) if ds.crs else None
        out["width"] = ds.width
        out["height"] = ds.height
        out["count"] = ds.count
        out["dtypes"] = [ds.dtypes[i] for i in range(1, ds.count + 1)]
        out["transform"] = list(ds.transform)[:6]
        out["nodata"] = [ds.nodatavals[i] for i in range(ds.count)]
        stats: List[Dict[str, Any]] = []
        for b in range(1, ds.count + 1):
            arr = ds.read(b, masked=True)
            valid = arr.compressed()
            if valid.size == 0:
                stats.append({"band": b, "empty": True})
                continue
            stats.append(
                {
                    "band": b,
                    "min": float(valid.min()),
                    "max": float(valid.max()),
                    "mean": float(valid.mean()),
                    "p02": float(__import__("numpy").percentile(valid, 2)),
                    "p98": float(__import__("numpy").percentile(valid, 98)),
                }
            )
        out["band_stats"] = stats
    return out


def hyp3_service_status() -> Dict[str, Any]:
    from app.services.external_data import hyp3_service

    return hyp3_service.hyp3_status()


def checklist(product_inspection: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    items = [
        ("polarisation_order", "UNVERIFIED", "Map HyP3 band names/order to VV/VH; do not assume."),
        ("sigma0_vs_gamma0", "UNVERIFIED", "RTC typically gamma0; REAL_S1_V1 spec is sigma0 dB."),
        ("linear_vs_db", "UNVERIFIED", "Compare dynamic range to REAL_S1 train percentiles."),
        ("resolution_px", "UNVERIFIED", "U-Net tiles 256 from 2048 products in V1; resample policy TBD."),
        (
            "crs_georeferencing",
            "PASS" if product_inspection and product_inspection.get("crs") else "PENDING",
            "HyP3 RTC is georeferenced; REAL_S1_V1 tiles are not.",
        ),
        (
            "nodata",
            "PENDING" if not product_inspection else "INSPECTED",
            "Align NoData with adapter; do not pass through to percentile norm blindly.",
        ),
        (
            "channel_statistics",
            "PENDING" if not product_inspection else "INSPECTED",
            "Compare per-band p02/p98 to REAL_S1_V1 train distribution.",
        ),
        ("normalisation", "BLOCKED", "Existing percentile norm is NOT auto-applied to HyP3 without adapter."),
        (
            "production_ingest",
            "BLOCKED",
            "HYP3_COMPATIBILITY NOT_VERIFIED_FOR_PRODUCTION_ML",
        ),
    ]
    return [{"check": a, "status": b, "notes": c} for a, b, c in items]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geotiff", type=Path, help="Optional local HyP3 RTC product to inspect")
    args = ap.parse_args()

    ensure_v2_staging_layout()
    staging = v2_staging_root()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    product = inspect_geotiff(args.geotiff) if args.geotiff else None
    if args.geotiff and not args.geotiff.is_file():
        product = {"status": "file_not_found", "path": str(args.geotiff)}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "marinex_contract": MARINEX_CONTRACT,
        "hyp3_status": hyp3_service_status(),
        "product_inspection": product,
        "checklist": checklist(product if product and product.get("status") == "ok" else None),
        "verdict": "NOT_VERIFIED_FOR_PRODUCTION_ML",
        "recommendation": "Dedicated radiometry adapter + distribution match on REAL_S1_V1 train before any ingest.",
    }

    out_json = staging / "hyp3" / "compatibility" / f"report_{ts}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    art = ROOT / "artifacts" / "ml_v2" / f"HYP3_COMPATIBILITY_{ts}.md"
    art.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# HyP3 ↔ MARINeX U-Net compatibility",
        "",
        f"- verdict: **{report['verdict']}**",
        f"- hyp3_status: `{report['hyp3_status']}`",
        "",
        "## Checklist",
        "",
        "| check | status | notes |",
        "|---|---|---|",
    ]
    for row in report["checklist"]:
        lines.append(f"| {row['check']} | {row['status']} | {row['notes']} |")
    if product:
        lines += ["", "## Product inspection", "", f"```json\n{json.dumps(product, indent=2)}\n```"]
    art.write_text("\n".join(lines), encoding="utf-8")
    print(art)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
