from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Any, Dict, List

from app.core.database import get_db
from app.repositories.incident_repo import IncidentRepository
from app.services.pipeline.orchestrator import IncidentPipelineOrchestrator
from app.schemas.sih26143_contracts import PipelineStepStatus

router = APIRouter(prefix="/pipeline", tags=["SIH26143 Pipeline"])


@router.post("/incidents/{incident_id}/slicks/{slick_id}/run")
def run_incident_pipeline(
    incident_id: str,
    slick_id: str,
    allow_demo_environment: bool = False,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if not IncidentRepository.get_by_id(db, incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    orch = IncidentPipelineOrchestrator()
    result = orch.run_post_detection(db, incident_id=incident_id, slick_id=slick_id, allow_demo_environment=allow_demo_environment)
    return {
        "incident_id": result.incident_id,
        "slick_id": result.slick_id,
        "steps": [s.model_dump() for s in result.steps],
        "artifacts": result.artifacts,
    }


@router.get("/health")
def pipeline_health() -> Dict[str, str]:
    return {"status": "ok", "contract_version": "1.0.0"}
