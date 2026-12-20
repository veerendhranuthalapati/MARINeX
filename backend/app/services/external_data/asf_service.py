"""ASF Search programmatic catalogue access."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from app.core.config import settings
from app.services.external_data.storage import load_download_index, save_download_index


def asf_package_available() -> bool:
    try:
        import asf_search  # noqa: F401

        return True
    except ImportError:
        return False


def bbox_to_wkt(west: float, south: float, east: float, north: float) -> str:
    return f"POLYGON(({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"


def probe_asf_search() -> int:
    import asf_search as asf

    wkt = bbox_to_wkt(71.0, 19.0, 72.0, 20.0)
    results = asf.search(
        platform=[asf.PLATFORM.SENTINEL1],
        intersectsWith=wkt,
        start="2024-01-01",
        end="2024-01-07",
        maxResults=1,
    )
    return len(results)


def _geojson_footprint(props: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    geom = props.get("footprint") or props.get("stringFootprint")
    if not geom:
        return None
    if isinstance(geom, str):
        try:
            import json

            return json.loads(geom)
        except json.JSONDecodeError:
            return None
    if isinstance(geom, dict):
        return geom
    return None


def serialize_granule(result: Any) -> Dict[str, Any]:
    props = dict(result.properties)
    geometry = getattr(result, "geometry", None)
    if not isinstance(geometry, dict) or geometry.get("type") not in ("Polygon", "MultiPolygon"):
        geometry = _geojson_footprint(props)
    return {
        "granule_name": props.get("sceneName") or props.get("granuleName") or props.get("fileID"),
        "file_id": props.get("fileID"),
        "platform": props.get("platform"),
        "processing_level": props.get("processingLevel"),
        "beam_mode": props.get("beamMode"),
        "polarization": props.get("polarization"),
        "flight_direction": props.get("flightDirection"),
        "start_time": props.get("startTime"),
        "stop_time": props.get("stopTime"),
        "bytes": props.get("bytes"),
        "url": props.get("url"),
        "browse": props.get("browse"),
        "footprint_geojson": geometry,
        "properties": {k: props.get(k) for k in props if k not in ("footprint", "stringFootprint")},
    }


def search_sentinel1(
    *,
    west: float,
    south: float,
    east: float,
    north: float,
    start: str,
    end: str,
    platform: Optional[str] = "SENTINEL-1",
    beam_mode: Optional[Sequence[str]] = None,
    polarization: Optional[Sequence[str]] = None,
    processing_level: Optional[str] = None,
    max_results: Optional[int] = None,
) -> Dict[str, Any]:
    if not asf_package_available():
        raise RuntimeError("asf_search package is not installed (see backend/requirements-earthdata.txt)")

    import asf_search as asf

    wkt = bbox_to_wkt(west, south, east, north)
    kwargs: Dict[str, Any] = {
        "platform": [platform] if platform else [asf.PLATFORM.SENTINEL1],
        "intersectsWith": wkt,
        "start": start,
        # The UI's date-only end means the end of that UTC calendar day.
        "end": f"{end}T23:59:59.999999Z" if len(end) == 10 else end,
        "maxResults": max_results or settings.ASF_SEARCH_MAX_RESULTS,
    }
    if beam_mode:
        kwargs["beamMode"] = list(beam_mode)
    if polarization:
        kwargs["polarization"] = list(polarization)
    if processing_level:
        kwargs["processingLevel"] = processing_level

    results = asf.search(**kwargs)
    items = [serialize_granule(r) for r in results]
    return {
        "query": {**kwargs, "bbox": [west, south, east, north]},
        "count": len(items),
        "results": items,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def vertex_search_url(west: float, south: float, east: float, north: float, start: str, end: str) -> str:
    """Best-effort Vertex deep link (user verifies in ASF UI)."""
    return (
        "https://search.asf.alaska.edu/#"
        f"?searchType=geo&polygon={west},{north},{east},{north},{east},{south},{west},{south}"
        f"&start={start}&end={end}&dataset=SENTINEL-1"
    )


def queue_download(granule_name: str, url: Optional[str], incident_id: Optional[str] = None) -> Dict[str, Any]:
    entries = load_download_index()
    entry_id = f"asf_dl_{uuid.uuid4().hex[:10]}"
    entry = {
        "id": entry_id,
        "granule_name": granule_name,
        "url": url,
        "incident_id": incident_id,
        "status": "QUEUED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "file_size_bytes": None,
        "local_path": None,
        "checksum_sha256": None,
        "error": None,
    }
    entries.append(entry)
    save_download_index(entries)
    return entry


def run_download(entry_id: str) -> Dict[str, Any]:
    from app.core.config import settings
    from app.services.external_data.earthdata_auth import auth_configured

    if not auth_configured():
        raise PermissionError("Earthdata credentials required for ASF download")

    import asf_search as asf

    entries = load_download_index()
    entry = next((e for e in entries if e["id"] == entry_id), None)
    if not entry:
        raise KeyError(entry_id)

    session = asf.ASFSession().auth_with_creds(
        settings.EARTHDATA_USERNAME,
        settings.EARTHDATA_PASSWORD,
    )
    granule_name = entry["granule_name"]
    results = asf.granule_search(granule_name)
    if not results:
        entry["status"] = "FAILED"
        entry["error"] = "Granule not found in ASF"
        save_download_index(entries)
        return entry

    from app.services.external_data.storage import ensure_external_layout

    dest_dir = ensure_external_layout() / "external/asf/acquisitions" / granule_name.replace("/", "_")
    dest_dir.mkdir(parents=True, exist_ok=True)
    entry["status"] = "DOWNLOADING"
    save_download_index(entries)

    try:
        paths = results[0].download(path=str(dest_dir), session=session)
        local = paths[0] if paths else None
        entry["status"] = "COMPLETE" if local else "FAILED"
        entry["local_path"] = str(local) if local else None
        if local:
            h = hashlib.sha256()
            with open(local, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            entry["checksum_sha256"] = h.hexdigest()
            entry["file_size_bytes"] = local.stat().st_size
    except Exception as e:
        entry["status"] = "FAILED"
        entry["error"] = str(e)

    save_download_index(entries)
    return entry
