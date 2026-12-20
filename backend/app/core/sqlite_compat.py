"""Additive compatibility migration for pre-attribution-v2 local SQLite databases.

Existing values and rows are preserved. New columns are nullable; Python-side
model defaults continue to apply to subsequently created objects.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path


ADDITIVE_COLUMNS = {
    "environmental_snapshots": {
        "product_name": "VARCHAR", "spatial_resolution_deg": "FLOAT", "temporal_resolution_hours": "FLOAT",
        "uncertainty": "JSON", "quality_flags": "JSON",
    },
    "vessels": {
        "callsign": "VARCHAR", "length_m": "FLOAT", "beam_m": "FLOAT", "draught_m": "FLOAT",
        "vessel_class": "VARCHAR", "gross_tonnage": "FLOAT", "deadweight_tonnage": "FLOAT",
        "year_built": "INTEGER", "registry_source": "VARCHAR", "identity_confidence": "FLOAT",
    },
    "ais_points": {
        "mmsi": "INTEGER", "rot": "FLOAT", "position_accuracy": "INTEGER", "raim_flag": "BOOLEAN",
        "msg_type": "INTEGER", "source_provider": "VARCHAR", "original_record_id": "VARCHAR",
        "reception_timestamp": "DATETIME", "quality_flags": "JSON",
    },
    "vessel_candidates": {
        "run_id": "VARCHAR", "event_id": "VARCHAR", "drift_score": "FLOAT", "ais_quality_score": "FLOAT",
        "sar_match_score": "FLOAT", "identity_score": "FLOAT", "positive_evidence": "JSON",
        "contradictory_evidence": "JSON", "missing_evidence": "JSON", "uncertainty_tier": "VARCHAR",
        "algorithm_version": "VARCHAR",
    },
}


def pending_columns(connection: sqlite3.Connection) -> list[tuple[str, str, str]]:
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    missing = []
    for table, columns in ADDITIVE_COLUMNS.items():
        if table not in tables:
            continue  # Fresh installations are handled by SQLAlchemy create_all.
        existing = {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
        missing.extend((table, name, typ) for name, typ in columns.items() if name not in existing)
    return missing


def migrate(connection: sqlite3.Connection) -> list[tuple[str, str, str]]:
    missing = pending_columns(connection)
    if not missing:
        return missing
    try:
        connection.execute("BEGIN IMMEDIATE")
        for table, name, typ in missing:
            connection.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {typ}')
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return missing


def backup_sqlite(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Backup already exists: {destination}")
    with sqlite3.connect(f"file:{source.resolve().as_posix()}?mode=ro", uri=True) as src:
        with sqlite3.connect(str(destination)) as dst:
            src.backup(dst)
