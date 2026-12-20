"""
Build the Golden Ray regional AIS Parquet and run existing V2 identity
and track services on it.

The nationwide MarineCadastre zip stays in raw/ais. Rows outside the
St. Simons box are counted and left in that zip. Invalid in-box rows are
written to an audit file. Blank IMO values stay blank.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from app.schemas.pilot_manifest import (  # noqa: E402
    AISRecord,
    EnvironmentRecord,
    PilotManifest,
    ProvenanceRecord,
    ResponsibleVessel,
    SatelliteRecord,
    SpillGeometryRecord,
    TimeWindow,
)
from app.services.ais.identity import resolve_vessel_identities  # noqa: E402
from app.services.ais.marinecadastre import (  # noqa: E402
    blank_to_none,
    parse_course_deg,
    parse_heading_deg,
    parse_imo,
    parse_speed_knots,
)
from app.services.ais.parquet_provider import ParquetAISProvider  # noqa: E402
from app.services.ais.track_reconstruction import VesselTrackService  # noqa: E402

DATA_ROOT = Path(r"C:\Users\veere\marinex_data\pilots\global_pilot_001")
ZIP_PATH = DATA_ROOT / "raw" / "ais" / "AIS_2019_09_08.zip"
ZIP_MEMBER = "AIS_2019_09_08.csv"
EXPECTED_SHA256 = "f25f4c046fdb7a9e8ab4f8e9bf676e6139276b967f6e44f795bef0e6682a23c7"
SOURCE_URL = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2019/AIS_2019_09_08.zip"
PROVIDER_ID = "noaa_marinecadastre_2019_09_08"
BBOX = (-81.7, 30.9, -81.1, 31.4)  # min_lon, min_lat, max_lon, max_lat
TARGET_MMSI = 538007762
EXTERNAL_IMO = 9775816
WINDOW_START = datetime(2019, 9, 8, 0, 0, tzinfo=timezone.utc)
WINDOW_END = datetime(2019, 9, 9, 0, 0, tzinfo=timezone.utc)

PARQUET_SCHEMA = pa.schema(
    [
        ("mmsi", pa.int64()),
        ("imo", pa.int64()),
        ("vessel_name", pa.string()),
        ("vessel_type", pa.string()),
        ("flag", pa.string()),
        ("callsign", pa.string()),
        ("longitude", pa.float64()),
        ("latitude", pa.float64()),
        ("timestamp", pa.timestamp("us", tz="UTC")),
        ("speed_knots", pa.float64()),
        ("course_deg", pa.float64()),
        ("heading_deg", pa.float64()),
        ("sog_raw", pa.float64()),
        ("cog_raw", pa.float64()),
        ("heading_raw", pa.float64()),
        ("nav_status", pa.string()),
        ("source_provider", pa.string()),
        ("source_row", pa.int64()),
    ]
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_float(value: object):
    text = blank_to_none(value)
    if text is None:
        return None
    return float(text)


def build_regional_table() -> dict:
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(ZIP_PATH)
    digest = _sha256(ZIP_PATH)
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"AIS zip checksum mismatch: {digest}")

    kept: list[dict] = []
    rejected: list[dict] = []
    stats = {
        "rows_scanned": 0,
        "outside_box_retained_in_raw_zip": 0,
        "unparsed_coordinates": 0,
        "kept": 0,
        "rejected_in_box": 0,
        "blank_imo_in_kept": 0,
        "sog_not_available": 0,
        "cog_not_available": 0,
        "heading_not_available": 0,
    }

    with zipfile.ZipFile(ZIP_PATH) as archive:
        with archive.open(ZIP_MEMBER) as member:
            reader = pd.read_csv(member, chunksize=250_000, dtype=str, keep_default_na=False)
            for chunk in reader:
                stats["rows_scanned"] += len(chunk)
                lat = pd.to_numeric(chunk["LAT"], errors="coerce")
                lon = pd.to_numeric(chunk["LON"], errors="coerce")
                unparsed = lat.isna() | lon.isna()
                stats["unparsed_coordinates"] += int(unparsed.sum())
                inside = lat.between(BBOX[1], BBOX[3]) & lon.between(BBOX[0], BBOX[2])
                stats["outside_box_retained_in_raw_zip"] += int((~inside & ~unparsed).sum())
                sub = chunk.loc[inside]
                file_row_base = stats["rows_scanned"] - len(chunk)
                for idx, row in sub.iterrows():
                    reasons = []
                    mmsi_text = blank_to_none(row["MMSI"])
                    mmsi = None
                    if mmsi_text is None or not mmsi_text.isdigit() or len(mmsi_text) != 9:
                        reasons.append("invalid_mmsi")
                    else:
                        mmsi = int(mmsi_text)
                    try:
                        ts = pd.to_datetime(row["BaseDateTime"], utc=True, errors="raise").to_pydatetime()
                    except Exception:
                        ts = None
                        reasons.append("invalid_timestamp")
                    if reasons:
                        stats["rejected_in_box"] += 1
                        rejected.append(
                            {
                                "mmsi": row["MMSI"],
                                "timestamp": row["BaseDateTime"],
                                "latitude": row["LAT"],
                                "longitude": row["LON"],
                                "reasons": "|".join(reasons),
                            }
                        )
                        continue
                    sog_raw = _optional_float(row["SOG"])
                    cog_raw = _optional_float(row["COG"])
                    heading_raw = _optional_float(row["Heading"])
                    speed = parse_speed_knots(row["SOG"])
                    course = parse_course_deg(row["COG"])
                    heading = parse_heading_deg(row["Heading"])
                    imo = parse_imo(row["IMO"])
                    if imo is None:
                        stats["blank_imo_in_kept"] += 1
                    if sog_raw is not None and speed is None:
                        stats["sog_not_available"] += 1
                    if cog_raw is not None and course is None:
                        stats["cog_not_available"] += 1
                    if heading_raw is not None and heading is None:
                        stats["heading_not_available"] += 1
                    kept.append(
                        {
                            "mmsi": mmsi,
                            "imo": imo,
                            "vessel_name": blank_to_none(row["VesselName"]),
                            "vessel_type": blank_to_none(row["VesselType"]),
                            "flag": None,
                            "callsign": blank_to_none(row["CallSign"]),
                            "longitude": float(row["LON"]),
                            "latitude": float(row["LAT"]),
                            "timestamp": ts,
                            "speed_knots": speed,
                            "course_deg": course,
                            "heading_deg": heading,
                            "sog_raw": sog_raw,
                            "cog_raw": cog_raw,
                            "heading_raw": heading_raw,
                            "nav_status": blank_to_none(row["Status"]),
                            "source_provider": PROVIDER_ID,
                            "source_row": file_row_base + int(idx),
                        }
                    )
                    stats["kept"] += 1

    out_dir = DATA_ROOT / "processed" / "ais" / "year=2019" / "month=09" / "day=08"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "ais_2019_09_08_st_simons.parquet"
    table = pa.Table.from_pylist(kept, schema=PARQUET_SCHEMA)
    pq.write_table(table, parquet_path)

    reject_path = DATA_ROOT / "interim" / "ais" / "rejected_in_box.csv"
    reject_path.parent.mkdir(parents=True, exist_ok=True)
    with reject_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["mmsi", "timestamp", "latitude", "longitude", "reasons"]
        )
        writer.writeheader()
        writer.writerows(rejected)

    stats["parquet_path"] = str(parquet_path)
    stats["parquet_sha256"] = _sha256(parquet_path)
    stats["rejected_path"] = str(reject_path)
    stats["raw_zip_sha256"] = digest
    return stats


def _run_v2(parquet_dir: Path) -> dict:
    provider = ParquetAISProvider(parquet_dir, source_name=PROVIDER_ID)
    vessels = provider.query_vessels(list(BBOX), WINDOW_START, WINDOW_END)
    observations = provider.get_positions(list(BBOX), WINDOW_START, WINDOW_END, limit=50_000)
    identities, mmsi_to_id = resolve_vessel_identities(observations)
    target_obs = [obs for obs in observations if obs.mmsi == TARGET_MMSI]
    target_identity = identities.get(mmsi_to_id.get(TARGET_MMSI, ""), None)

    service = VesselTrackService()
    summaries = []
    target_audit = []
    for vessel in vessels:
        obs = [item for item in observations if item.mmsi == vessel.mmsi]
        track = service.reconstruct(vessel.id, vessel.mmsi, obs, window_start=WINDOW_START, window_end=WINDOW_END)
        summaries.append(
            {
                "mmsi": vessel.mmsi,
                "vessel_id": vessel.id,
                "vessel_name": vessel.vessel_name,
                "imo_from_messages": vessel.imo,
                "raw_count": len(obs),
                "usable_count": track.coverage_metrics.get("usable_count"),
                "flagged_count": track.coverage_metrics.get("flagged_count"),
                "segment_count": track.coverage_metrics.get("segment_count"),
                "interpolated_fraction": track.coverage_metrics.get("interpolated_fraction"),
                "max_gap_seconds": track.coverage_metrics.get("max_gap_seconds"),
            }
        )
        if vessel.mmsi != TARGET_MMSI:
            continue
        for flagged in track.flagged_observations:
            target_audit.append(
                {
                    "kind": "flagged_observation",
                    "timestamp_utc": flagged.timestamp_utc.isoformat(),
                    "latitude": flagged.latitude,
                    "longitude": flagged.longitude,
                    "quality_flags": "|".join(flagged.quality_flags),
                    "is_interpolated": False,
                    "interpolation_method": "",
                    "position_uncertainty_m": "",
                }
            )
        for segment in track.segments:
            for point in segment.points:
                if not point.is_interpolated:
                    continue
                target_audit.append(
                    {
                        "kind": "interpolated_point",
                        "timestamp_utc": point.timestamp_utc.isoformat(),
                        "latitude": point.latitude,
                        "longitude": point.longitude,
                        "quality_flags": "|".join(point.quality_flags),
                        "is_interpolated": True,
                        "interpolation_method": point.interpolation_method or "",
                        "position_uncertainty_m": point.position_uncertainty_m,
                    }
                )

    audit_path = DATA_ROOT / "interim" / "ais" / "golden_ray_track_audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "kind",
                "timestamp_utc",
                "latitude",
                "longitude",
                "quality_flags",
                "is_interpolated",
                "interpolation_method",
                "position_uncertainty_m",
            ],
        )
        writer.writeheader()
        writer.writerows(target_audit)

    target_name = target_identity.vessel_name if target_identity else None
    return {
        "provider_available": provider.is_available,
        "provider_id": provider.get_source_information()["provider_id"],
        "provider_type": provider.get_source_information()["provider_type"],
        "sample_csv_used": False,
        "vessel_count": len(vessels),
        "observation_count": len(observations),
        "target_observation_count": len(target_obs),
        "target_imo_values": sorted({obs.imo for obs in target_obs if obs.imo}),
        "target_first_utc": min((obs.timestamp_utc for obs in target_obs), default=None),
        "target_last_utc": max((obs.timestamp_utc for obs in target_obs), default=None),
        "target_vessel_id": mmsi_to_id.get(TARGET_MMSI),
        "target_identity_name": target_name,
        "target_identity_imo": target_identity.imo if target_identity else None,
        "target_identity_confidence": target_identity.identity_confidence if target_identity else None,
        "target_identity_conflicts": target_identity.identity_conflicts if target_identity else [],
        "external_imo_not_applied": EXTERNAL_IMO,
        "identities": [item.model_dump(mode="json") for item in identities.values()],
        "track_summaries": summaries,
        "target_audit_rows": len(target_audit),
        "target_audit_path": str(audit_path),
    }


def _iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(value)


def write_manifest(stats: dict, v2: dict) -> None:
    manifest = PilotManifest(
        pilot_id="global_pilot_001",
        incident_id="golden_ray_2019",
        incident_name="M/V Golden Ray, St. Simons Sound",
        country="United States",
        event_time=TimeWindow(
            earliest_utc="2019-09-08T00:00:00Z",
            latest_utc="2019-09-08T23:59:59Z",
            uncertainty_minutes=None,
        ),
        responsible_vessel=ResponsibleVessel(
            name="GOLDEN RAY",
            imo=EXTERNAL_IMO,
            mmsi=TARGET_MMSI,
            imo_present_in_ais_messages=False,
            identity_sources=[
                "USCG hearing exhibit particulars IMO 9775816, recorded in discovery/selection_report.md",
                "NOAA MarineCadastre AIS_2019_09_08 MMSI 538007762 position messages",
            ],
        ),
        satellite=SatelliteRecord(
            product_id="S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A",
            acquisition_start_utc="2019-09-08T11:25:19Z",
            acquisition_stop_utc="2019-09-08T11:25:44Z",
            georeferenced=False,
        ),
        spill_geometry=SpillGeometryRecord(),
        ais=AISRecord(
            provider=PROVIDER_ID,
            coverage_start_utc=_iso(v2.get("target_first_utc")),
            coverage_end_utc=_iso(v2.get("target_last_utc")),
            track_count=int(v2["vessel_count"]),
            observation_count=int(v2["observation_count"]),
            responsible_vessel_track_available=int(v2["target_observation_count"]) > 0,
            license_status="US government public domain",
            parquet_dir=str(DATA_ROOT / "processed" / "ais"),
            sample_csv_used=False,
        ),
        wind=EnvironmentRecord(status="BLOCKED_NO_CDS_API_KEY"),
        currents=EnvironmentRecord(status="BLOCKED_NO_COPERNICUS_MARINE_LOGIN"),
        provenance=ProvenanceRecord(
            sources=[SOURCE_URL],
            licenses=["US government public domain"],
            checksums_verified=True,
        ),
        blocked_stages=[
            "sentinel1_download_and_georeference_check",
            "spill_geometry",
            "era5_wind",
            "copernicus_marine_currents",
            "drift",
            "attribution_run",
        ],
        notes={
            "ais_resolved_vessel_name": v2.get("target_identity_name"),
            "imo_on_target_messages": v2["target_imo_values"],
            "external_imo_not_written_into_observations": EXTERNAL_IMO,
            "rows_scanned": stats["rows_scanned"],
            "rows_kept": stats["kept"],
            "attribution_not_run": True,
        },
    )
    path = DATA_ROOT / "manifests" / "pilot_manifest.json"
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def main() -> None:
    reuse = "--reuse-parquet" in sys.argv
    if reuse:
        previous = json.loads((DATA_ROOT / "validation" / "ais_parquet_validation.json").read_text(encoding="utf-8"))
        stats = previous["build"]
    else:
        stats = build_regional_table()
    parquet_dir = DATA_ROOT / "processed" / "ais"
    v2 = _run_v2(parquet_dir)
    validation_dir = DATA_ROOT / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    payload = {"build": stats, "v2": {k: v for k, v in v2.items() if k != "identities"}}
    payload["v2"]["target_first_utc"] = _iso(v2["target_first_utc"])
    payload["v2"]["target_last_utc"] = _iso(v2["target_last_utc"])
    (validation_dir / "ais_parquet_validation.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    (validation_dir / "identity_resolution.json").write_text(
        json.dumps(
            {
                "external_imo_not_applied": EXTERNAL_IMO,
                "target_mmsi": TARGET_MMSI,
                "target_vessel_id": v2["target_vessel_id"],
                "target_identity_imo": v2["target_identity_imo"],
                "target_identity_confidence": v2["target_identity_confidence"],
                "target_identity_conflicts": v2["target_identity_conflicts"],
                "identities": v2["identities"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (validation_dir / "track_reconstruction.json").write_text(
        json.dumps({"tracks": v2["track_summaries"], "target_audit_path": v2["target_audit_path"]}, indent=2),
        encoding="utf-8",
    )
    write_manifest(stats, v2)
    checksum_line = f"{stats['parquet_sha256']}  {stats['parquet_path']}\n"
    checksum_path = DATA_ROOT / "manifests" / "file_checksums.sha256"
    existing = checksum_path.read_text(encoding="utf-8") if checksum_path.exists() else ""
    if stats["parquet_sha256"] not in existing:
        checksum_path.write_text(existing + checksum_line, encoding="utf-8")
    provenance = {
        "script": "scripts/pilots/build_golden_ray_ais.py",
        "source_url": SOURCE_URL,
        "raw_zip_sha256": stats["raw_zip_sha256"],
        "parquet_sha256": stats["parquet_sha256"],
        "bbox": list(BBOX),
        "imo_policy": "Blank AIS IMO stays null. USCG IMO 9775816 is not written into observations.",
        "sample_csv_used": False,
    }
    (DATA_ROOT / "manifests" / "processing_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "kept": stats["kept"],
                "rejected_in_box": stats["rejected_in_box"],
                "vessels": v2["vessel_count"],
                "target_points": v2["target_observation_count"],
                "target_imo_in_messages": v2["target_imo_values"],
                "target_identity_imo": v2["target_identity_imo"],
            }
        )
    )


if __name__ == "__main__":
    main()
