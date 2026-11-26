"""
Audit REAL_S1_V1 manifest + optional GlobalOSD-SAR / Deep-SAR SOS roots.

Never mutates source archives. Writes inventory + quality reports to staging.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root


def _scan_tree(root: Path, extensions: Tuple[str, ...], limit_files: int = 5000) -> Dict[str, Any]:
    if not root.is_dir():
        return {"status": "NOT_FOUND", "path": str(root)}
    files: List[Path] = []
    for ext in extensions:
        files.extend(root.rglob(f"*{ext}"))
        if len(files) >= limit_files:
            break
    files = files[:limit_files]
    sizes = [p.stat().st_size for p in files if p.is_file()]
    return {
        "status": "FOUND",
        "path": str(root),
        "n_files_sampled": len(files),
        "total_bytes_sampled": sum(sizes),
        "extensions": extensions,
        "sample_paths": [str(p) for p in files[:15]],
    }


def _audit_real_s1_manifest() -> Dict[str, Any]:
    import csv

    csv_path = ROOT / "data" / "manifests" / "REAL_S1_V1.csv"
    if not csv_path.is_file():
        return {"status": "MISSING"}
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    classes = Counter(r.get("class") for r in rows)
    downloaded = sum(1 for r in rows if str(r.get("downloaded", "")).lower() in ("true", "1", "yes"))
    parents = Counter(r.get("parent_scene_id") for r in rows)
    return {
        "status": "OK",
        "n_samples": len(rows),
        "class_distribution": dict(classes),
        "unique_parent_scenes": len(parents),
        "downloaded_pairs_on_host": downloaded,
        "doi_sources": [
            "10.5281/zenodo.8346860",
            "10.5281/zenodo.8253899",
            "10.5281/zenodo.13761290",
        ],
        "input_contract": "2-band float32 TIFF 2048x2048 sigma0 dB (spec); georeferenced=false",
        "locked_test": "Part III zenodo 13761290 — never for fit/tune",
    }


def main() -> int:
    ensure_v2_staging_layout()
    staging = v2_staging_root()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    data = Path(os.environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    globalosd = Path(
        os.environ.get("GLOBALOSD_SAR_ROOT", str(data / "raw" / "globalosd_sar"))
    )
    sos = Path(os.environ.get("DEEP_SAR_SOS_ROOT", str(data / "raw" / "deep_sar_sos")))

    sos_pairing = {}
    phase05 = ROOT / "artifacts" / "ml_v2" / "PHASE05_MATERIALISE.json"
    if phase05.is_file():
        loaded = json.loads(phase05.read_text(encoding="utf-8")).get("task2_sos", {})
        sos_pairing = {
            "matched_pairs": loaded.get("matched_pairs"),
            "sensor_image_counts": loaded.get("sensor_image_counts"),
            "sensor_mask_counts": loaded.get("sensor_mask_counts"),
            "missing_masks": loaded.get("missing_masks"),
            "missing_images": loaded.get("missing_images"),
        }

    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "REAL_S1_V1": _audit_real_s1_manifest(),
        "GlobalOSD_SAR": {
            "doi": "10.5281/zenodo.15286918",
            "env": "GLOBALOSD_SAR_ROOT",
            "root": str(globalosd),
            "catalogue_only": not any(
                globalosd.rglob("*.tif")
            ) if globalosd.is_dir() else True,
            "scan": _scan_tree(globalosd, (".tif", ".tiff", ".png", ".npz", ".json", ".shp"))
            if globalosd.is_dir()
            else {"status": "NOT_FOUND"},
            "notes": "Shapefile catalogue materialised; raster patches not on disk unless separately downloaded.",
        },
        "Refined_Deep_SAR_SOS": {
            "doi": "10.5281/zenodo.15298010",
            "env": "DEEP_SAR_SOS_ROOT",
            "root": str(sos),
            "scan": _scan_tree(sos, (".tif", ".tiff", ".png", ".7z", ".zip"))
            if sos.is_dir()
            else {"status": "NOT_FOUND"},
            "pairing": sos_pairing,
            "notes": "Separate PALSAR HH from Sentinel-1 VV before any unified pipeline.",
        },
        "duplicates_and_leakage": {
            "status": "PENDING_FULL_ARCHIVE_SCAN",
            "real_s1_leakage_script": "scripts/audit_real_s1.py",
        },
        "training_allowed": False,
    }

    json_path = staging / "reports" / f"MULTI_DATASET_AUDIT_{ts}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = staging / "reports" / f"MULTI_DATASET_AUDIT_{ts}.md"
    v1 = report["REAL_S1_V1"]
    lines = [
        "# Multi-dataset audit",
        "",
        f"- generated: {report['generated_at']}",
        "",
        "## REAL_S1_V1",
        "",
        f"- samples: **{v1.get('n_samples', 'N/A')}**",
        f"- classes: `{v1.get('class_distribution')}`",
        f"- downloaded on this host: **{v1.get('downloaded_pairs_on_host', 0)}** (pilot tier; full archives on Zenodo)",
        "",
        "## GlobalOSD-SAR",
        "",
        f"- status: `{report['GlobalOSD_SAR']['scan'].get('status')}`",
        "",
        "## Refined Deep-SAR SOS",
        "",
        f"- status: `{report['Refined_Deep_SAR_SOS']['scan'].get('status')}`",
        "",
        "Set `GLOBALOSD_SAR_ROOT` and `DEEP_SAR_SOS_ROOT` after download, then re-run this script.",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "artifacts" / "ml_v2").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "ml_v2" / "MULTI_DATASET_AUDIT.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
