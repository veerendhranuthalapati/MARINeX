"""
Validated AIS CSV ingestion with explicit rejection reporting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

MMSI_RE = re.compile(r"^\d{9}$")

COLUMN_ALIASES = {
    "mmsi": ["mmsi", "MMSI", "vessel_mmsi"],
    "timestamp": ["timestamp", "Timestamp", "time_utc", "base_date_time"],
    "latitude": ["latitude", "lat", "Lat", "LAT"],
    "longitude": ["longitude", "lon", "Lon", "LONGITUDE"],
    "speed_knots": ["speed_knots", "sog", "SOG", "speed_over_ground"],
    "course_degrees": ["course_degrees", "cog", "COG", "course_over_ground"],
    "heading_degrees": ["heading_degrees", "heading", "Heading"],
    "navigation_status": ["navigation_status", "nav_status", "NavStatus"],
    "vessel_name": ["vessel_name", "VesselName", "shipname"],
    "vessel_type": ["vessel_type", "VesselType", "shiptype"],
}


@dataclass
class AISIngestionReport:
    source: str
    total_rows: int = 0
    accepted: int = 0
    rejected: int = 0
    duplicate_records: int = 0
    invalid_mmsi: int = 0
    invalid_coordinates: int = 0
    invalid_timestamps: int = 0
    suspicious_speed: int = 0
    out_of_region: int = 0
    missing_columns: List[str] = field(default_factory=list)
    rejection_samples: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "total_rows": self.total_rows,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "duplicate_records": self.duplicate_records,
            "invalid_mmsi": self.invalid_mmsi,
            "invalid_coordinates": self.invalid_coordinates,
            "invalid_timestamps": self.invalid_timestamps,
            "suspicious_speed": self.suspicious_speed,
            "out_of_region": self.out_of_region,
            "missing_columns": self.missing_columns,
            "rejection_samples": self.rejection_samples[:20],
        }


def _resolve_columns(df: pd.DataFrame) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    lower = {c.lower(): c for c in df.columns}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = alias.lower()
            if key in lower:
                mapping[canonical] = lower[key]
                break
    return mapping


def ingest_ais_csv(
    input_path: Path,
    *,
    source_name: str,
    output_path: Optional[Path] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    bbox: Optional[List[float]] = None,
    max_sog_knots: float = 55.0,
) -> AISIngestionReport:
    report = AISIngestionReport(source=source_name)
    if not input_path.is_file():
        report.missing_columns = ["file_not_found"]
        return report

    df = pd.read_csv(input_path)
    report.total_rows = len(df)
    colmap = _resolve_columns(df)
    for req in ("mmsi", "timestamp", "latitude", "longitude"):
        if req not in colmap:
            report.missing_columns.append(req)

    if report.missing_columns:
        report.rejected = report.total_rows
        return report

    accepted_rows: List[Dict[str, Any]] = []
    seen: set = set()

    for idx, row in df.iterrows():
        reasons: List[str] = []
        try:
            mmsi_raw = str(int(row[colmap["mmsi"]]))
        except (ValueError, TypeError):
            mmsi_raw = str(row[colmap["mmsi"]]).strip().split(".")[0]
        if not MMSI_RE.match(mmsi_raw):
            report.invalid_mmsi += 1
            reasons.append("invalid_mmsi")

        try:
            lat = float(row[colmap["latitude"]])
            lon = float(row[colmap["longitude"]])
        except (ValueError, TypeError):
            report.invalid_coordinates += 1
            reasons.append("invalid_coordinates")
            lat = lon = 999.0

        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            report.invalid_coordinates += 1
            reasons.append("coordinate_range")

        try:
            ts = pd.to_datetime(row[colmap["timestamp"]], utc=True).to_pydatetime()
        except Exception:
            report.invalid_timestamps += 1
            reasons.append("invalid_timestamp")
            ts = None

        if bbox and ts is not None:
            min_lon, min_lat, max_lon, max_lat = bbox
            if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                report.out_of_region += 1
                reasons.append("out_of_region")

        if start_time and ts and ts < start_time.astimezone(timezone.utc):
            reasons.append("before_start")
        if end_time and ts and ts > end_time.astimezone(timezone.utc):
            reasons.append("after_end")

        sog = 0.0
        if "speed_knots" in colmap and pd.notna(row[colmap["speed_knots"]]):
            try:
                sog = float(row[colmap["speed_knots"]])
                if sog < 0 or sog > max_sog_knots:
                    report.suspicious_speed += 1
                    reasons.append("suspicious_speed")
            except (ValueError, TypeError):
                pass

        key = (mmsi_raw, ts.isoformat() if ts else "")
        if key in seen and ts is not None:
            report.duplicate_records += 1
            reasons.append("duplicate")

        if reasons:
            report.rejected += 1
            if len(report.rejection_samples) < 20:
                report.rejection_samples.append({"row": int(idx), "reasons": reasons})
            continue

        seen.add(key)
        out = {
            "mmsi": int(mmsi_raw),
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "latitude": lat,
            "longitude": lon,
            "speed_knots": sog,
            "source": source_name,
        }
        for opt in ("course_degrees", "heading_degrees", "navigation_status", "vessel_name", "vessel_type"):
            if opt in colmap and pd.notna(row.get(colmap[opt])):
                out[opt] = row[colmap[opt]]
        accepted_rows.append(out)
        report.accepted += 1

    if output_path and accepted_rows:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(accepted_rows).to_csv(output_path, index=False)

    return report