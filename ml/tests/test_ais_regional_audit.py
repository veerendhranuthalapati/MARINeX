from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))
from app.services.ais.regional_audit import count_archive_box, ingest_frame, target_track


def frame(rows):
    return pd.DataFrame(rows, columns=['mmsi', 'timestamp', 'latitude', 'longitude'])


def test_invalid_coordinates_rejected_once():
    accepted, removed, stats = ingest_frame(frame([
        (123456789, '2024-01-01T00:00:00Z', 91, 1),
        (123456789, '2024-01-01T00:01:00Z', None, 1),
        (123456789, '2024-01-01T00:02:00Z', 12, 1),
    ]))
    assert len(accepted) == 1 and len(removed) == 2
    assert stats['invalid_coordinate_rows'] == 2 and stats['invalid_rows'] == 2


def test_duplicates_use_mmsi_and_utc_time():
    accepted, removed, stats = ingest_frame(frame([
        (123456789, '2024-01-01T00:00:00Z', 12, 1),
        (123456789, '2024-01-01T01:00:00+01:00', 12, 1),
        (987654321, '2024-01-01T00:00:00', 12, 1),
    ]))
    assert len(accepted) == 2 and stats['duplicate_rows'] == 1
    assert removed.iloc[0]['_input_row'] == 1
    assert str(accepted.iloc[0]['timestamp'].tz) == 'UTC'


def test_gap_threshold_strict_and_configurable():
    accepted, _, _ = ingest_frame(frame([
        (123456789, '2024-01-01T00:00:00Z', 12, 1),
        (123456789, '2024-01-01T01:00:00Z', 12, 1),
        (123456789, '2024-01-01T02:00:01Z', 12, 1),
    ]))
    assert target_track(accepted, 123456789, 60)['segments'] == 2
    assert target_track(accepted, 123456789, 61)['segments'] == 1
    assert target_track(accepted, 123456789, 60)['longest_gap_seconds'] == 3601


def test_box_counts_raw_zip_and_includes_edges(tmp_path):
    archive = tmp_path / 'ais.zip'
    data = b'LAT,LON\n30.9,-81.7\n31.4,-81.1\n31,-81.0\nmissing,-81.4\n'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('ais.csv', data)
    result = count_archive_box(archive, 'ais.csv', (-81.7, 30.9, -81.1, 31.4), chunksize=2)
    assert result == {'rows_scanned': 4, 'inside_box': 2, 'invalid_coordinates': 1}
