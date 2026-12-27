"""Read-only regional AIS ingestion and bounded national-archive counting."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from app.schemas.attribution_contracts import AISObservationContract
from app.services.ais.track_reconstruction import VesselTrackService


def ingest_frame(frame: pd.DataFrame):
    """Validate positions and UTC timestamps, retaining first valid MMSI/time row."""
    required = {'mmsi', 'timestamp', 'latitude', 'longitude'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required AIS columns: {sorted(missing)}')
    rows = frame.copy().reset_index(drop=True)
    rows['_input_row'] = range(len(rows))
    mmsi = pd.to_numeric(rows['mmsi'], errors='coerce')
    lat = pd.to_numeric(rows['latitude'], errors='coerce')
    lon = pd.to_numeric(rows['longitude'], errors='coerce')
    timestamps = pd.to_datetime(rows['timestamp'], utc=True, errors='coerce', format='mixed')
    valid_mmsi = mmsi.between(100000000, 999999999) & (mmsi % 1 == 0)
    valid_coords = lat.between(-90, 90) & lon.between(-180, 180)
    valid_time = timestamps.notna()
    rows['mmsi'] = mmsi
    rows['latitude'], rows['longitude'], rows['timestamp'] = lat, lon, timestamps
    valid = valid_mmsi & valid_coords & valid_time
    rejected = rows.loc[~valid, ['_input_row', 'mmsi', 'timestamp', 'latitude', 'longitude']].copy()
    rejected['reason'] = [','.join(reason for flag, reason in ((not a, 'invalid_mmsi'),
        (not b, 'invalid_coordinates'), (not c, 'invalid_timestamp')) if flag)
        for a, b, c in zip(valid_mmsi[~valid], valid_coords[~valid], valid_time[~valid])]
    good = rows.loc[valid].copy()
    duplicates = good.duplicated(['mmsi', 'timestamp'], keep='first')
    removed = good.loc[duplicates, ['_input_row', 'mmsi', 'timestamp', 'latitude', 'longitude']].copy()
    removed['reason'] = 'duplicate_mmsi_timestamp'
    accepted = good.loc[~duplicates].copy()
    accepted['mmsi'] = accepted['mmsi'].astype('int64')
    return accepted, pd.concat([rejected, removed], ignore_index=True), {
        'input_rows': len(rows), 'accepted_rows': len(accepted),
        'invalid_rows': len(rejected), 'duplicate_rows': len(removed),
        'invalid_mmsi_rows': int((~valid_mmsi).sum()),
        'invalid_coordinate_rows': int((~valid_coords).sum()),
        'invalid_timestamp_rows': int((~valid_time).sum()),
    }


def target_track(frame: pd.DataFrame, mmsi: int, gap_minutes: float):
    if gap_minutes <= 0:
        raise ValueError('gap threshold must be positive')
    subset = frame.loc[frame['mmsi'] == mmsi].sort_values('timestamp')
    observations = [AISObservationContract(mmsi=int(row.mmsi), latitude=float(row.latitude),
        longitude=float(row.longitude), timestamp_utc=row.timestamp.to_pydatetime(),
        source_provider='noaa_marinecadastre_2019_09_08') for row in subset.itertuples()]
    track = VesselTrackService(max_gap_minutes=gap_minutes).reconstruct(
        vessel_id=f'vessel_{mmsi}', mmsi=mmsi, observations=observations)
    # Include gaps between segments, unlike per-segment max gaps.
    gap = subset['timestamp'].diff().dt.total_seconds().max() if len(subset) > 1 else None
    return {'mmsi': mmsi, 'points': len(subset), 'segments': len(track.segments),
        'longest_gap_seconds': None if pd.isna(gap) else float(gap),
        'track_usable_points': track.coverage_metrics['usable_count'],
        'track_flagged_points': track.coverage_metrics['flagged_count'],
        'gap_threshold_minutes': gap_minutes}


def count_archive_box(path: Path, member: str, bbox, chunksize: int = 250_000):
    """Count the national CSV's finite coordinates inside inclusive box edges."""
    west, south, east, north = bbox
    counts = {'rows_scanned': 0, 'inside_box': 0, 'invalid_coordinates': 0}
    with zipfile.ZipFile(path) as archive, archive.open(member) as source:
        for chunk in pd.read_csv(source, usecols=['LAT', 'LON'], chunksize=chunksize, dtype=str):
            lat = pd.to_numeric(chunk['LAT'], errors='coerce')
            lon = pd.to_numeric(chunk['LON'], errors='coerce')
            valid = lat.between(-90, 90) & lon.between(-180, 180)
            inside = valid & lat.between(south, north, inclusive='both') & lon.between(west, east, inclusive='both')
            counts['rows_scanned'] += len(chunk)
            counts['inside_box'] += int(inside.sum())
            counts['invalid_coordinates'] += int((~valid).sum())
    return counts
