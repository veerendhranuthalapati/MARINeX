"""NASA Earthdata / ASF integration API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.logging import logger
from app.schemas.earthdata import (
    AsfDownloadRequest,
    AsfSearchRequest,
    ExternalProvenanceRequest,
    HarmonyOscarSubsetRequest,
    Hyp3SubmitRequest,
    OscarPointRequest,
)
from app.services.evidence import EvidenceService
from app.services.external_data import asf_service, gibs_service, hyp3_service, registry
from app.services.external_data.storage import load_download_index
from app.services.external_data.earthdata_auth import auth_configured
from app.services.external_data.provenance import build_provenance

router = APIRouter(prefix="/earthdata", tags=["Earthdata"])


HYP3_COMPATIBILITY: Dict[str, Any] = {
    "status": "NOT_VERIFIED_FOR_PRODUCTION_ML",
    "summary": "HyP3 RTC products are radiometrically terrain-corrected GeoTIFFs with different scaling and band semantics than the frozen MARINeX VV/VH/DIFF percentile pipeline.",
    "marinex_unet_contract": {
        "channels": "VV, VH, VV-VH (3x)",
        "normalization": "per-image percentile clip (2-98%) then [0,1]",
        "sigma0_units_assumption": "dB float from training pairs",
        "model_artifact": "models/best_model/marinex_unet_v1.pt",
    },
    "required_before_ingest": [
        "Compare band order, units (dB vs linear), pixel spacing, CRS, nodata.",
        "Run controlled statistics vs REAL_S1_V1 train distribution.",
        "Build a dedicated adapter — do not auto-route HyP3 output to ProductionMLDetector.",
    ],
    "integration_status": "IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED",
}


@router.get("/sources")
def list_external_sources(probe: bool = True) -> Dict[str, Any]:
    return {
        "auth_configured": auth_configured(),
        "sources": registry.list_sources(probe=probe),
    }


@router.get("/auth/status")
def earthdata_auth_status() -> Dict[str, Any]:
    return {
        "auth_configured": auth_configured(),
        "hyp3_enabled": settings.ASF_HYP3_ENABLED,
        "oscar_enabled": settings.NASA_OSCAR_ENABLED,
        "harmony_enabled": settings.NASA_HARMONY_ENABLED,
        "gibs_enabled": settings.NASA_GIBS_ENABLED,
        "message": "Credentials are read server-side only (EARTHDATA_USERNAME/PASSWORD or EARTHDATA_TOKEN).",
    }


@router.post("/asf/search")
def asf_search(body: AsfSearchRequest) -> Dict[str, Any]:
    b = body.bbox
    try:
        return asf_service.search_sentinel1(
            west=b.west,
            south=b.south,
            east=b.east,
            north=b.north,
            start=body.start,
            end=body.end,
            platform=body.platform,
            beam_mode=body.beam_mode,
            polarization=body.polarization,
            processing_level=body.processing_level,
            max_results=body.max_results,
        )
    except RuntimeError as e:
        if not asf_service.asf_package_available():
            raise HTTPException(status_code=503, detail="ASF search is unavailable: install backend/requirements-earthdata.txt in the backend environment.") from e
        logger.warning("ASF catalogue search failed (%s)", type(e).__name__)
        raise HTTPException(status_code=502, detail="ASF catalogue search failed. Check the backend connection and try again.") from e
    except Exception as e:
        logger.warning("ASF catalogue search failed (%s)", type(e).__name__)
        raise HTTPException(status_code=502, detail="ASF catalogue search failed. Check the backend connection and try again.") from e


@router.get("/asf/vertex-url")
def asf_vertex_url(
    west: float,
    south: float,
    east: float,
    north: float,
    start: str,
    end: str,
) -> Dict[str, str]:
    return {
        "url": asf_service.vertex_search_url(west, south, east, north, start, end),
        "note": "Opens ASF Vertex in a new tab for manual verification.",
    }


@router.post("/asf/downloads")
def asf_queue_download(body: AsfDownloadRequest) -> Dict[str, Any]:
    return asf_service.queue_download(body.granule_name, body.url, body.incident_id)


@router.get("/asf/downloads")
def asf_list_downloads() -> List[Dict[str, Any]]:
    return load_download_index()


@router.post("/asf/downloads/{entry_id}/run")
def asf_run_download(entry_id: str) -> Dict[str, Any]:
    try:
        return asf_service.run_download(entry_id)
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/hyp3/status")
def hyp3_integration_status() -> Dict[str, Any]:
    return hyp3_service.hyp3_status()


@router.post("/hyp3/jobs/rtc")
def hyp3_submit_rtc(body: Hyp3SubmitRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    try:
        job = hyp3_service.submit_rtc_job(body.granule_name, body.job_name)
        if body.incident_id:
            prov = build_provenance(
                provider="ASF",
                service_name="HyP3",
                granule_or_scene_id=body.granule_name,
                processing_options={"product_type": "RTC"},
                extra={"job_id": job.get("job_id"), "status_code": job.get("status_code")},
            )
            EvidenceService.record_external_dataset(
                db,
                incident_id=body.incident_id,
                title="HyP3 RTC job submitted",
                summary=f"RTC job for granule {body.granule_name}",
                provenance=prov,
                value=job,
            )
        return job
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/hyp3/jobs")
def hyp3_list_jobs(status_code: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    try:
        return hyp3_service.list_jobs(status_code=status_code, limit=limit)
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e


@router.post("/oscar/point")
def oscar_point(body: OscarPointRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    try:
        from app.services.external_data.oscar_service import fetch_point_currents

        data = fetch_point_currents(body.latitude, body.longitude, body.timestamp)
        if body.incident_id:
            prov = build_provenance(
                provider="NASA PO.DAAC",
                service_name="OSCAR",
                dataset_short_name=settings.NASA_OSCAR_SHORT_NAME,
                collection_id=settings.NASA_OSCAR_COLLECTION_ID,
                doi="10.5067/OSCAR-25N20",
                variables=["u", "v"],
                units="m/s",
                geographic_extent=[body.longitude - 0.5, body.latitude - 0.5, body.longitude + 0.5, body.latitude + 0.5],
            )
            EvidenceService.record_external_dataset(
                db,
                incident_id=body.incident_id,
                title="OSCAR surface current sample",
                summary=f"u/v at {body.latitude:.3f}°N {body.longitude:.3f}°E",
                provenance=prov,
                value=data,
            )
        return data
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.post("/harmony/oscar/subset")
def harmony_oscar_subset(body: HarmonyOscarSubsetRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    b = body.bbox
    try:
        from app.services.external_data.harmony_service import submit_oscar_subset

        result = submit_oscar_subset(
            west=b.west,
            south=b.south,
            east=b.east,
            north=b.north,
            time_start=body.timestamp,
            variables=body.variables,
        )
        if body.incident_id:
            prov = build_provenance(
                provider="NASA",
                service_name="Harmony",
                dataset_short_name=settings.NASA_OSCAR_SHORT_NAME,
                collection_id=settings.NASA_OSCAR_COLLECTION_ID,
                variables=body.variables,
                geographic_extent=[b.west, b.south, b.east, b.north],
                extra={"harmony_request_id": result.get("id")},
            )
            EvidenceService.record_external_dataset(
                db,
                incident_id=body.incident_id,
                title="Harmony OSCAR subset",
                summary="Spatial/temporal OSCAR subset via Harmony",
                provenance=prov,
                value={"status": result.get("status"), "local_path": result.get("local_result_path")},
            )
        return result
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/gibs/layers")
def gibs_layers() -> List[Dict[str, str]]:
    return gibs_service.list_layers()


@router.get("/gibs/tiles/{layer}/{time}/{z}/{x}/{y}.jpg")
def gibs_tile(layer: str, time: str, z: int, x: int, y: int) -> Response:
    try:
        data = gibs_service.fetch_wms_tile(layer, time, z, x, y)
        return Response(content=data, media_type="image/jpeg")
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/compatibility/hyp3")
def hyp3_model_compatibility() -> Dict[str, Any]:
    return HYP3_COMPATIBILITY


@router.get("/research/links")
def research_links() -> Dict[str, Any]:
    return {
        "giovanni": {
            "url": "https://giovanni.earthdata.nasa.gov/",
            "integration_status": "EXTERNAL_RESEARCH_LINK_ONLY",
            "description": "NASA web-based analysis for time-series and maps; use Earthdata Login.",
        },
        "opensciencelab": {
            "url": "https://opensarlab.asf.alaska.edu/",
            "integration_status": "EXTERNAL_RESEARCH_LINK_ONLY",
            "description": "ASF Jupyter SAR research workspace — optional; do not auto-export investigation data.",
        },
        "worldview": {
            "url": "https://worldview.earthdata.nasa.gov/",
            "integration_status": "EXTERNAL_RESEARCH_LINK_ONLY",
            "description": "Browse NASA imagery; GIBS layers are integrated in-map where enabled.",
        },
    }


@router.post("/provenance")
def record_provenance(body: ExternalProvenanceRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    rec = EvidenceService.record_external_dataset(
        db,
        incident_id=body.incident_id,
        title=body.title,
        summary=body.summary,
        provenance=body.provenance,
        value=body.value,
    )
    if not rec:
        raise HTTPException(status_code=400, detail="Could not record evidence (missing incident?)")
    return {"status": "recorded", "evidence_id": rec.id}
