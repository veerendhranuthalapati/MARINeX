"""Provenance payloads for external datasets."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional


def build_provenance(
    *,
    provider: str,
    service_name: str,
    dataset_short_name: str = "",
    collection_id: str = "",
    granule_or_scene_id: str = "",
    dataset_version: str = "",
    acquisition_time: Optional[str] = None,
    processing_time: Optional[str] = None,
    geographic_extent: Optional[list[float]] = None,
    variables: Optional[list[str]] = None,
    units: str = "",
    processing_options: Optional[Dict[str, Any]] = None,
    software_version: str = "",
    source_url: str = "",
    doi: str = "",
    checksum_sha256: Optional[str] = None,
    incident_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "provider": provider,
        "service_name": service_name,
        "dataset_short_name": dataset_short_name,
        "collection_id": collection_id,
        "granule_or_scene_id": granule_or_scene_id,
        "dataset_version": dataset_version,
        "acquisition_timestamp": acquisition_time,
        "processing_timestamp": processing_time,
        "download_timestamp": datetime.now(timezone.utc).isoformat(),
        "geographic_extent": geographic_extent,
        "variables_used": variables or [],
        "units": units,
        "processing_options": processing_options or {},
        "software_version": software_version,
        "source_url": source_url,
        "doi": doi or None,
        "checksum_sha256": checksum_sha256,
        "incident_id": incident_id,
        **(extra or {}),
    }
