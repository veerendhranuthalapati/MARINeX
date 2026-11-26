"""Sample-level registry rows for multi-source dataset audit (CSV)."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class RegistryRow:
    dataset_name: str
    source_url: str
    doi: str
    licence: str
    original_file: str
    scene_id: str
    patch_id: str
    acquisition_time: str
    geographic_location: str
    sensor: str
    polarisation: str
    input_units: str
    spatial_resolution_m: str
    image_dimensions: str
    ground_truth_type: str
    annotation_provenance: str
    annotation_confidence: str
    original_split: str
    internal_split: str
    sha256: str
    notes: str


REGISTRY_COLUMNS = [f.name for f in fields(RegistryRow)]


def sha256_file(path: Path, max_bytes: Optional[int] = None) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            read += len(chunk)
            if max_bytes is not None and read >= max_bytes:
                break
    return h.hexdigest()


def write_registry_csv(path: Path, rows: Iterable[RegistryRow]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS)
        w.writeheader()
        for r in row_list:
            w.writerow(asdict(r))
    return len(row_list)


def append_registry_rows(path: Path, rows: Iterable[RegistryRow]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.is_file()
    added = 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS)
        if not existing:
            w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
            added += 1
    return added


def row_from_asf_granule(meta: Dict[str, Any], *, local_path: Optional[str] = None) -> RegistryRow:
    sha = ""
    if local_path:
        p = Path(local_path)
        if p.is_file():
            sha = sha256_file(p) or ""
    return RegistryRow(
        dataset_name="ASF_S1_PILOT",
        source_url=meta.get("url") or "https://search.asf.alaska.edu/",
        doi="",
        licence="NASA/ASF Sentinel-1 product terms",
        original_file=local_path or "",
        scene_id=str(meta.get("granule_name") or meta.get("file_id") or ""),
        patch_id="",
        acquisition_time=str(meta.get("start_time") or ""),
        geographic_location=str(meta.get("region_id") or "see footprint"),
        sensor="Sentinel-1",
        polarisation=str(meta.get("polarization") or ""),
        input_units="NOT_VERIFIED (GRD product; not assumed dB)",
        spatial_resolution_m="NOT_VERIFIED",
        image_dimensions="NOT_VERIFIED",
        ground_truth_type="UNLABELED",
        annotation_provenance="NONE — catalog acquisition only",
        annotation_confidence="N/A",
        original_split="N/A",
        internal_split="STAGING_HOLD",
        sha256=sha,
        notes="Do not merge into REAL_S1_V1 training without label + radiometry validation.",
    )
