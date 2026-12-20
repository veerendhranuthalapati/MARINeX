"""
V2 Vessel Identification, Multi-Hypothesis Drift & Explainable Attribution API.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.attribution_run import AttributionRun
from app.models.spill_event import SpillEvent
from app.repositories.evidence_repo import json_safe
from app.repositories.incident_repo import IncidentRepository
from app.repositories.scene_repo import SceneRepository
from app.repositories.slick_repo import SlickRepository
from app.schemas.attribution_contracts import EventValidationTier
from app.services.attribution.investigation_service import AttributionInvestigationService
from app.services.attribution.ranking import VesselRankingService
from app.services.reporting.generator import ReportGeneratorService
from app.services.spill_event.service import SpillEventService

router = APIRouter(tags=["Attribution V2 & Spill Events"])


class AttributionV2RunRequest(BaseModel):
    age_hours: List[float] = Field(default_factory=lambda: [1.5, 4.0, 8.0, 12.0])
    drift_buffer_km: float = Field(25.0, ge=5.0, le=150.0)
    allow_demo_env_fallback: bool = False
    allow_unverified_upstream: bool = False
    min_candidate_score: float = Field(50.0, ge=0.0, le=100.0)
    validation_tier_override: Optional[EventValidationTier] = None


class EventReviewRequest(BaseModel):
    validation_tier: EventValidationTier
    reviewer: str = "Duty Officer"
    notes: str = ""


class BatchAttributionRequest(BaseModel):
    slick_ids: List[str]
    config: AttributionV2RunRequest = Field(default_factory=AttributionV2RunRequest)


@router.get("/events/{event_id}")
def get_spill_event(event_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ev = db.query(SpillEvent).filter(SpillEvent.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail=f"SpillEvent '{event_id}' not found.")
    return {
        "event_id": ev.id,
        "scene_id": ev.scene_id,
        "slick_id": ev.slick_id,
        "incident_id": ev.incident_id,
        "event_validation_tier": ev.event_validation_tier,
        "review_status": ev.review_status,
        "event_confidence": ev.event_confidence,
        "georeferenced": ev.georeferenced,
        "crs": ev.crs,
        "centroid": ev.centroid,
        "area_km2": ev.area_km2,
        "geometry_geojson": ev.geometry_geojson,
        "pixel_geometry": ev.pixel_geometry,
        "acquisition_meta": ev.acquisition_meta,
        "detection_uncertainty": ev.detection_uncertainty,
        "age_hypotheses": ev.age_hypotheses,
        "provenance": ev.provenance,
    }


@router.post("/events/{event_id}/review")
def review_spill_event(
    event_id: str, req: EventReviewRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    ev = db.query(SpillEvent).filter(SpillEvent.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail=f"SpillEvent '{event_id}' not found.")
    ev.event_validation_tier = req.validation_tier.value
    ev.review_status = f"REVIEWED_BY_{req.reviewer}"
    db.commit()
    return {
        "event_id": ev.id,
        "event_validation_tier": ev.event_validation_tier,
        "review_status": ev.review_status,
    }


@router.post("/attribution/v2/{slick_id}/run")
def run_attribution_v2(
    slick_id: str,
    req: AttributionV2RunRequest = AttributionV2RunRequest(),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    slick = SlickRepository.get_by_id(db, slick_id)
    if not slick:
        raise HTTPException(status_code=404, detail=f"Slick '{slick_id}' not found.")
    scene = SceneRepository.get_by_id(db, slick.scene_id) if slick.scene_id else None
    incident = (
        IncidentRepository.get_by_id(db, slick.incident_id)
        if getattr(slick, "incident_id", None)
        else None
    )

    event = SpillEventService.build_from_slick_and_scene(
        slick=slick,
        scene=scene,
        incident=incident,
        validation_tier=req.validation_tier_override,
        age_hours=req.age_hours,
    )
    ranking_svc = VesselRankingService(
        min_candidate_score=req.min_candidate_score,
        allow_unverified_upstream=req.allow_unverified_upstream,
    )
    svc = AttributionInvestigationService(ranking_service=ranking_svc)
    res = svc.run_for_event(
        event=event,
        db=db,
        incident_id=getattr(slick, "incident_id", None),
        drift_buffer_km=req.drift_buffer_km,
        allow_demo_env_fallback=req.allow_demo_env_fallback,
        persist=True,
    )

    tracks_serialized = {
        vid: {
            "vessel_id": tr.vessel_id,
            "mmsi": tr.mmsi,
            "coverage_metrics": tr.coverage_metrics,
            "movement": tr.movement.__dict__,
            "segments": [s.model_dump(mode="json") for s in tr.segments],
            "flagged_count": len(tr.flagged_observations),
        }
        for vid, tr in res["tracks"].items()
    }

    report_md = ReportGeneratorService.generate_v2_forensic_markdown(res)
    return json_safe({
        "event": res["event"].model_dump(mode="json"),
        "run": res["run"].model_dump(mode="json"),
        "drift": res["drift"],
        "tracks": tracks_serialized,
        "gfw_events": res["gfw_events"],
        "sar_matching": res["sar_matching"],
        "search_window": res.get("search_window"),
        "report_markdown": report_md,
    })


@router.get("/attribution/v2/runs/{run_id}")
def get_attribution_v2_run(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    row = db.query(AttributionRun).filter(AttributionRun.id == run_id).first()
    if not row:
        raise HTTPException(status_code=404, detail=f"AttributionRun '{run_id}' not found.")
    return row.results_json or {"run_id": row.id, "conclusion": row.conclusion}


@router.get("/attribution/v2/{slick_id}/latest")
def get_latest_attribution_v2(slick_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return the latest full run, including an empty abstention, for this slick."""
    row = (db.query(AttributionRun).filter(AttributionRun.slick_id == slick_id)
           .order_by(AttributionRun.created_at.desc(), AttributionRun.id.desc()).first())
    if not row:
        raise HTTPException(status_code=404, detail="No V2 attribution run for this slick.")
    if not row.results_json:
        raise HTTPException(status_code=500, detail="The latest V2 run has no stored result.")
    return row.results_json


@router.post("/attribution/v2/batch")
def run_attribution_v2_batch(
    req: BatchAttributionRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    outputs: List[Dict[str, Any]] = []
    for sid in req.slick_ids:
        try:
            out = run_attribution_v2(slick_id=sid, req=req.config, db=db)
            outputs.append({"slick_id": sid, "status": "OK", "run": out["run"]})
        except HTTPException as exc:
            outputs.append({"slick_id": sid, "status": "ERROR", "detail": exc.detail})
    return {"total": len(req.slick_ids), "results": outputs}
