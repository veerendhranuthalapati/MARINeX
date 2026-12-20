from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Query
from app.core.config import settings
from app.services.ais.csv_provider import CSVAISProvider
from app.services.ais.mock_provider import MockAISProvider
from app.services.ais.gfw_provider import GFWAISProvider
from app.services.ais.parquet_provider import ParquetAISProvider
from app.services.ais.ingestion import ingest_ais_csv
from app.schemas.ais import VesselSchema, AISQueryRequest, VesselTrajectoryResponse

router = APIRouter(prefix="/ais", tags=["AIS Vessel Intelligence"])


import functools


@functools.lru_cache(maxsize=1)
def get_ais_provider():
    if settings.PARQUET_AIS_DIR:
        pq = ParquetAISProvider(Path(settings.PARQUET_AIS_DIR))
        if pq.is_available:
            return pq
    # Prefer CSV provider with sample data; fallback to mock if empty
    csv_p = CSVAISProvider()
    if csv_p._df is not None and not csv_p._df.empty:
        return csv_p
    return MockAISProvider()


@router.post("/query", response_model=List[VesselSchema])
def query_vessels(req: AISQueryRequest):
    """Query vessels transiting a geographic bounding box during a specific time window."""
    provider = get_ais_provider()
    return provider.query_vessels(
        bounding_box=req.bounding_box,
        start_time=req.start_time,
        end_time=req.end_time,
        vessel_types=req.vessel_types,
    )


@router.get("/trajectories/{vessel_id}", response_model=VesselTrajectoryResponse)
def get_vessel_trajectory(
    vessel_id: str,
    start_time: Optional[datetime] = Query(None),
    end_time: Optional[datetime] = Query(None),
):
    """Retrieve full chronological trajectory breadcrumbs for a vessel."""
    provider = get_ais_provider()
    traj = provider.get_vessel_trajectory(vessel_id, start_time, end_time)
    if not traj:
        raise HTTPException(status_code=404, detail=f"Trajectory for vessel '{vessel_id}' not found.")
    return traj


@router.get("/corridor/all", response_model=List[VesselTrajectoryResponse])
def get_all_corridor_trajectories(
    min_lon: float = Query(71.0),
    min_lat: float = Query(19.0),
    max_lon: float = Query(71.8),
    max_lat: float = Query(19.6),
    start_time: Optional[datetime] = Query(None),
    end_time: Optional[datetime] = Query(None),
):
    """Retrieve all vessel trajectories within the shipping corridor for map visualization."""
    provider = get_ais_provider()
    bbox = [min_lon, min_lat, max_lon, max_lat]
    t0 = start_time or datetime(2026, 3, 1, 0, 0, 0)
    t1 = end_time or datetime(2026, 3, 1, 8, 0, 0)
    return provider.get_all_trajectories_in_window(bbox, t0, t1)


@router.get("/positions")
def get_ais_positions_paginated(
    min_lon: float = Query(-180.0),
    min_lat: float = Query(-90.0),
    max_lon: float = Query(180.0),
    max_lat: float = Query(90.0),
    start_time: Optional[datetime] = Query(None),
    end_time: Optional[datetime] = Query(None),
    limit: int = Query(200, ge=1, le=5000),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    provider = get_ais_provider()
    t0 = start_time or datetime(2020, 1, 1, tzinfo=timezone.utc)
    t1 = end_time or datetime(2030, 1, 1, tzinfo=timezone.utc)
    obs = provider.get_positions([min_lon, min_lat, max_lon, max_lat], t0, t1, limit=limit, offset=offset)
    return {
        "count": len(obs),
        "limit": limit,
        "offset": offset,
        "source": provider.get_source_information(),
        "positions": [o.model_dump(mode="json") for o in obs],
    }


@router.get("/coverage")
def get_ais_coverage(
    min_lon: float = Query(71.0),
    min_lat: float = Query(19.0),
    max_lon: float = Query(71.8),
    max_lat: float = Query(19.6),
    start_time: Optional[datetime] = Query(None),
    end_time: Optional[datetime] = Query(None),
) -> Dict[str, Any]:
    provider = get_ais_provider()
    t0 = start_time or datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    t1 = end_time or datetime(2026, 3, 1, 8, 0, 0, tzinfo=timezone.utc)
    bbox = [min_lon, min_lat, max_lon, max_lat]
    gfw = GFWAISProvider()
    return {
        "local_provider": provider.get_coverage_metadata(bbox, t0, t1),
        "gfw_provider": gfw.get_coverage_metadata(bbox, t0, t1),
    }


@router.get("/gfw/events")
def query_gfw_events(
    min_lon: float = Query(...),
    min_lat: float = Query(...),
    max_lon: float = Query(...),
    max_lat: float = Query(...),
    start_time: datetime = Query(...),
    end_time: datetime = Query(...),
    limit: int = Query(50, ge=1, le=500),
) -> Dict[str, Any]:
    gfw = GFWAISProvider()
    if not gfw.is_configured:
        return {"configured": False, "events": [], "note": "GFW_API_TOKEN not configured."}
    evs = gfw.get_vessel_events(
        bounding_box=[min_lon, min_lat, max_lon, max_lat],
        start_time=start_time,
        end_time=end_time,
        limit=limit,
    )
    return {"configured": True, "count": len(evs), "events": evs}


@router.get("/vessels/{identifier}/identity")
def resolve_vessel_identity_endpoint(identifier: str) -> Dict[str, Any]:
    provider = get_ais_provider()
    local_id = provider.get_vessel_static_data(identifier)
    gfw = GFWAISProvider()
    gfw_id = gfw.get_vessel_static_data(identifier) if gfw.is_configured else None
    if not local_id and not gfw_id:
        raise HTTPException(status_code=404, detail=f"No vessel identity found for '{identifier}'.")
    return {
        "identifier": identifier,
        "local_identity": local_id.model_dump(mode="json") if local_id else None,
        "gfw_identity": gfw_id.model_dump(mode="json") if gfw_id else None,
    }
