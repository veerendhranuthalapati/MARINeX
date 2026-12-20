"""
SIH26143 incident pipeline orchestration with partial-failure tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.schemas.drift import DriftSimulationRequest
from app.schemas.sih26143_contracts import PipelineStepStatus
from app.services.detection.characterizer import SlickCharacterizer
from app.services.environmental.service import EnvironmentalService
from app.services.drift.service import MockDriftService
from app.repositories.slick_repo import SlickRepository
from app.repositories.scene_repo import SceneRepository


@dataclass
class PipelineRunResult:
    incident_id: str
    slick_id: Optional[str] = None
    steps: List[PipelineStepStatus] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)

    def add_step(self, step: str, status: str, error: Optional[str] = None, **refs: str) -> None:
        self.steps.append(
            PipelineStepStatus(step=step, status=status, error=error, artifact_refs=refs)
        )


class IncidentPipelineOrchestrator:
    """Coordinates detection follow-on stages without blocking on optional providers."""

    def __init__(self) -> None:
        self._drift = MockDriftService()
        self._env = EnvironmentalService()

    def run_post_detection(
        self,
        db: Session,
        *,
        incident_id: str,
        slick_id: str,
        run_drift: bool = True,
        run_attribution: bool = True,
        allow_demo_environment: bool = False,
    ) -> PipelineRunResult:
        result = PipelineRunResult(incident_id=incident_id, slick_id=slick_id)
        slick = SlickRepository.get_by_id(db, slick_id)
        if not slick:
            result.add_step("load_slick", "FAILED", error="slick_not_found")
            return result
        result.add_step("load_slick", "COMPLETED", slick_id=slick_id)

        scene = SceneRepository.get_by_id(db, slick.scene_id) if slick.scene_id else None
        coords = []
        if slick.geometry and slick.geometry.get("coordinates"):
            coords = slick.geometry["coordinates"][0]

        try:
            if coords:
                char = SlickCharacterizer.characterize_polygon(coords, confidence=slick.confidence or 0.5)
                result.artifacts["characterization"] = char.model_dump()
            else:
                result.add_step("characterization", "SKIPPED", error="no_geometry")
            if coords:
                result.add_step("characterization", "COMPLETED", characterization_id=slick_id)
        except Exception as exc:
            result.add_step("characterization", "FAILED", error=str(exc))

        try:
            if not allow_demo_environment:
                raise ValueError("historical_environment_provider_not_configured")
            lat = scene.latitude if scene else (coords[0][1] if coords else 0.0)
            lon = scene.longitude if scene else (coords[0][0] if coords else 0.0)
            obs_time = slick.detected_at or datetime.now(timezone.utc)
            snap = self._env.get_conditions_for_slick(slick_id, lat, lon, obs_time)
            result.artifacts["environment"] = snap.model_dump(mode="json")
            result.add_step("environment", "DEMO", environment_id=snap.id)
        except Exception as exc:
            result.add_step("environment", "SKIPPED", error=str(exc))

        if run_drift and scene and slick.geometry and "environment" in result.artifacts:
            try:
                centroid = result.artifacts.get("characterization", {}).get("centroid")
                if not centroid and coords:
                    centroid = [
                        sum(p[0] for p in coords) / len(coords),
                        sum(p[1] for p in coords) / len(coords),
                    ]
                wind_u = result.artifacts["environment"]["wind"]["u_component_mps"]
                wind_v = result.artifacts["environment"]["wind"]["v_component_mps"]
                cur_u = result.artifacts["environment"]["ocean_current"]["u_component_mps"]
                cur_v = result.artifacts["environment"]["ocean_current"]["v_component_mps"]
                hind = self._drift.simulate(
                    slick_id=slick_id,
                    centroid=centroid,
                    start_time=obs_time,
                    req=DriftSimulationRequest(duration_hours=3.0, direction="HINDCAST"),
                    wind_u=wind_u,
                    wind_v=wind_v,
                    current_u=cur_u,
                    current_v=cur_v,
                )
                result.artifacts["drift_hindcast"] = hind.model_dump(mode="json")
                result.add_step("drift_hindcast", "DEMO", simulation_id=hind.id)
                fwd = self._drift.simulate(
                    slick_id=slick_id,
                    centroid=centroid,
                    start_time=obs_time,
                    req=DriftSimulationRequest(duration_hours=2.0, direction="FORECAST"),
                    wind_u=wind_u,
                    wind_v=wind_v,
                    current_u=cur_u,
                    current_v=cur_v,
                )
                result.artifacts["drift_forecast"] = fwd.model_dump(mode="json")
                result.add_step("drift_forecast", "DEMO", simulation_id=fwd.id)
            except Exception as exc:
                result.add_step("drift", "FAILED", error=str(exc))
        else:
            result.add_step("drift", "SKIPPED", error="environment_unavailable" if run_drift else None)

        if run_attribution:
            result.add_step("attribution", "SKIPPED", error="legacy_attribution_uses_demo_forcing_use_v2")

        return result
