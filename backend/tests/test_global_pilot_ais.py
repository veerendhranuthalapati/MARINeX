"""Sanitized checks for the Golden Ray AIS adapter. Real pilot files are opt-in."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app.core.config import settings
from app.schemas.pilot_manifest import PilotManifest
from app.services.ais.csv_provider import CSVAISProvider
from app.services.ais.marinecadastre import parse_course_deg, parse_heading_deg, parse_imo, parse_speed_knots
from app.services.ais.parquet_provider import ParquetAISProvider
from app.services.attribution.investigation_service import build_default_ais_provider


def test_marinecadastre_sentinels_stay_null():
    assert parse_imo("") is None
    assert parse_imo("9775816") == 9775816
    assert parse_speed_knots("102.3") is None
    assert parse_speed_knots("0.2") == 0.2
    assert parse_course_deg("360") is None
    assert parse_course_deg("12.5") == 12.5
    assert parse_heading_deg("511") is None
    assert parse_heading_deg("90") == 90.0


def test_parquet_provider_reads_blank_imo(tmp_path: Path):
    path = tmp_path / "year=2019" / "month=09" / "day=08"
    path.mkdir(parents=True)
    table = pa.table(
        {
            "mmsi": [538007762],
            "imo": pa.array([None], type=pa.int64()),
            "vessel_name": ["GOLDEN RAY"],
            "vessel_type": ["70"],
            "flag": pa.array([None], type=pa.string()),
            "longitude": [-81.4],
            "latitude": [31.13],
            "timestamp": [datetime(2019, 9, 8, 11, 25, tzinfo=timezone.utc)],
            "speed_knots": [0.1],
            "course_deg": [10.0],
            "heading_deg": pa.array([None], type=pa.float64()),
            "nav_status": ["1"],
        }
    )
    pq.write_table(table, path / "fixture.parquet")
    provider = ParquetAISProvider(tmp_path, source_name="SYNTHETIC_FIXTURE")
    start = datetime(2019, 9, 8, tzinfo=timezone.utc)
    end = datetime(2019, 9, 9, tzinfo=timezone.utc)
    obs = provider.get_positions([-81.7, 30.9, -81.1, 31.4], start, end, limit=10)
    assert provider.get_source_information()["provider_id"] == "SYNTHETIC_FIXTURE"
    assert len(obs) == 1
    assert obs[0].mmsi == 538007762
    assert obs[0].imo is None
    assert obs[0].vessel_name == "GOLDEN RAY"


def test_partial_manifest_keeps_missing_stages_empty():
    manifest = PilotManifest(
        pilot_id="global_pilot_001",
        incident_id="golden_ray_2019",
        incident_name="M/V Golden Ray",
        country="United States",
    )
    assert manifest.satellite.georeferenced is False
    assert manifest.spill_geometry.path is None
    assert manifest.wind.status == "NOT_ACQUIRED"
    assert manifest.ais.sample_csv_used is False


def test_sample_csv_is_labeled():
    info = CSVAISProvider(csv_path=Path("missing_sample.csv")).get_source_information()
    assert info["provider_id"] == "SAMPLE_DATA"
    assert info["sample_csv_used"] is True


def test_pilot_mode_does_not_fall_back_to_sample_csv(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(settings, "MARINEX_PILOT_ID", "global_pilot_001")
    monkeypatch.setattr(settings, "MARINEX_PILOT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(settings, "PARQUET_AIS_DIR", "")
    monkeypatch.setattr(settings, "GFW_API_TOKEN", "")
    provider = build_default_ais_provider()
    assert provider.get_source_information()["primary"] is None


@pytest.mark.skipif(
    not os.environ.get("MARINEX_PILOT_DATA_ROOT"),
    reason="real pilot data is opt-in",
)
def test_real_pilot_parquet_has_target_track():
    root = Path(os.environ["MARINEX_PILOT_DATA_ROOT"])
    provider = ParquetAISProvider(root / "processed" / "ais", source_name="noaa_marinecadastre_2019_09_08")
    assert provider.is_available
    start = datetime(2019, 9, 8, tzinfo=timezone.utc)
    end = datetime(2019, 9, 9, tzinfo=timezone.utc)
    obs = provider.get_positions([-81.7, 30.9, -81.1, 31.4], start, end, limit=50_000)
    target = [item for item in obs if item.mmsi == 538007762]
    assert target
    assert all(item.imo is None for item in target)
