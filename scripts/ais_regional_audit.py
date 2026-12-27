"""Create a read-only Golden Ray AIS audit in the approved reports folder."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.services.ais.regional_audit import count_archive_box, ingest_frame, target_track

RAW_HASH = 'f25f4c046fdb7a9e8ab4f8e9bf676e6139276b967f6e44f795bef0e6682a23c7'
REGIONAL_HASH = '69c8541422c5c2bf9ee207a9134da487cf075fd326b6e47fba8af79d1c695b64'
BBOX = (-81.7, 30.9, -81.1, 31.4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--regional', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--gap-minutes', type=float, default=60.0)
    p.add_argument('--checks-before', default='NOT RUN')
    p.add_argument('--checks-after', default='NOT RUN')
    args = p.parse_args()
    out = ROOT / 'reports' / 'ais_2026-12-24'
    out.mkdir(parents=True, exist_ok=True)
    regional = pd.read_parquet(args.regional)
    accepted, removed, stats = ingest_frame(regional)
    target = target_track(accepted, 538007762, args.gap_minutes)
    national = count_archive_box(args.archive, 'AIS_2019_09_08.csv', BBOX)
    accepted.to_parquet(out / 'regional_accepted.parquet', index=False)
    removed.to_csv(out / 'removals.csv', index=False)
    checks = {'before': args.checks_before, 'after': args.checks_after,
              'complete_ml_suite': 'NOT RUN: includes real split access and writes outside the permitted reports directory'}
    expected = {'duplicate_rows': 2, 'accepted_rows': 12587, 'target_points': 402,
                'target_segments': 1, 'target_longest_gap_seconds': 362.0}
    actual = {'duplicate_rows': stats['duplicate_rows'], 'accepted_rows': stats['accepted_rows'],
              'target_points': target['points'], 'target_segments': target['segments'],
              'target_longest_gap_seconds': target['longest_gap_seconds']}
    mismatches = {k: {'expected': v, 'observed': actual[k]} for k, v in expected.items() if actual[k] != v}
    manifest = {'label': 'REAL historical AIS; search window, not wreck position',
        'raw_archive': {'path': str(args.archive), 'sha256_user_provided_not_rehashed': RAW_HASH},
        'regional_parquet': {'path': str(args.regional), 'sha256_user_provided_not_rehashed': REGIONAL_HASH},
        'bbox_west_south_east_north': BBOX, 'bbox_edges': 'inclusive',
        'gap_threshold_minutes': args.gap_minutes, 'ingestion': stats, 'target': target,
        'national_archive': national, 'expected_checks': expected, 'mismatches': mismatches,
        'checks': checks, 'source_of_hashes': 'user-provided; not recomputed',
        'limits': ['No spill polygon established.', 'No vessel attribution was performed.',
                   'AIS absence is not evidence of vessel absence.']}
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    report = f'''# Golden Ray historical AIS pipeline report

**REAL historical AIS; search window, not wreck position.** No verified slick polygon or real vessel attribution is established.

- Gap threshold: {args.gap_minutes:g} minutes; gaps strictly greater than this split a trajectory.
- Regional Parquet: {stats['input_rows']} rows, {stats['accepted_rows']} accepted, {stats['duplicate_rows']} duplicate MMSI/UTC-time removals, {stats['invalid_rows']} invalid rows. Removal details: `removals.csv`.
- Target MMSI {target['mmsi']}: {target['points']} accepted points, {target['segments']} segments, longest gap {target['longest_gap_seconds']} seconds; usable {target['track_usable_points']}, flagged {target['track_flagged_points']}.
- National ZIP CSV: {national['rows_scanned']} rows scanned, {national['inside_box']} in the search window, {national['invalid_coordinates']} invalid coordinates. Window west {BBOX[0]}, south {BBOX[1]}, east {BBOX[2]}, north {BBOX[3]}; all four edges are inclusive. No timestamp, MMSI, or deduplication filter is applied to the ZIP count.
- Expected-value mismatches: {json.dumps(mismatches) if mismatches else 'none'}.
- Original ZIP SHA-256: `{RAW_HASH}`; regional Parquet SHA-256: `{REGIONAL_HASH}`. Both are user-supplied values, **not re-hashed in this run**.
- Checks before: {args.checks_before}; after: {args.checks_after}.
- Full ML suite: {checks['complete_ml_suite']}.

Duplicates use the first valid MMSI/timestamp record after normalization to UTC. Invalid records are logged; category counts can overlap. This is a historical positional record, not proof of a discharge, a complete maritime traffic census, or vessel liability. The national ZIP and original Parquet were read only; results were written under this report directory.
'''
    (out / 'AIS_PIPELINE_REPORT.md').write_text(report, encoding='utf-8')
    print(json.dumps({'ingestion': stats, 'target': target, 'national': national, 'mismatches': mismatches}, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
