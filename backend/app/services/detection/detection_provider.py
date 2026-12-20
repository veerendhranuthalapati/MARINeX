"""
SIH26143 DetectionProvider façade over existing detectors.

Does not load REAL_S1 training weights; uses DetectionService routing (MOCK / classical / production).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.services.detection.service import DetectionService


class DetectionProvider:
    """Accepts scene references; returns detection metadata and slick records via service layer."""

    def __init__(self) -> None:
        self._service = DetectionService()

    def run_on_scene(
        self,
        db,
        *,
        scene_id: str,
        method: str = "MOCK",
        incident_id: Optional[str] = None,
        image_source: Optional[Any] = None,
    ) -> Dict[str, Any]:
        slicks, meta = self._service.run_on_scene(
            db=db,
            scene_id=scene_id,
            method=method,
            incident_id=incident_id,
            image_source=image_source,
        )
        return {
            "slicks": slicks,
            "metadata": meta,
            "model_name": meta.get("method", method),
            "georeferencing_note": (
                "Georeferencing follows attached scene metadata; REAL_S1 NPZ inputs remain "
                "non-geolocated unless external CRS is supplied."
            ),
        }