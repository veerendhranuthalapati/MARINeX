from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class BBoxQuery(BaseModel):
    west: float
    south: float
    east: float
    north: float


class AsfSearchRequest(BaseModel):
    bbox: BBoxQuery
    start: str
    end: str
    platform: Optional[str] = "SENTINEL-1"
    beam_mode: Optional[List[str]] = None
    polarization: Optional[List[str]] = None
    processing_level: Optional[str] = None
    max_results: Optional[int] = Field(default=None, ge=1, le=1000)

    @model_validator(mode="after")
    def validate_search_window(self):
        b = self.bbox
        if not all(math.isfinite(v) for v in (b.west, b.south, b.east, b.north)):
            raise ValueError("Bounding box coordinates must be finite")
        if not (-180 <= b.west < b.east <= 180 and -90 <= b.south < b.north <= 90):
            raise ValueError("Use a valid bounding box with west < east and south < north; antimeridian searches must be split")
        try:
            times = [datetime.fromisoformat(value.replace("Z", "+00:00")) for value in (self.start, self.end)]
        except ValueError as exc:
            raise ValueError("Start and end must be ISO dates or timestamps") from exc
        times = [t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc) for t in times]
        if times[0] > times[1]:
            raise ValueError("Start must not be later than end")
        return self


class AsfDownloadRequest(BaseModel):
    granule_name: str
    url: Optional[str] = None
    incident_id: Optional[str] = None


class Hyp3SubmitRequest(BaseModel):
    granule_name: str
    job_name: Optional[str] = None
    incident_id: Optional[str] = None


class OscarPointRequest(BaseModel):
    latitude: float
    longitude: float
    timestamp: datetime
    incident_id: Optional[str] = None
    slick_id: Optional[str] = None


class HarmonyOscarSubsetRequest(BaseModel):
    bbox: BBoxQuery
    timestamp: datetime
    variables: Optional[List[str]] = Field(default_factory=lambda: ["u", "v"])
    incident_id: Optional[str] = None


class ExternalProvenanceRequest(BaseModel):
    incident_id: str
    title: str
    summary: str
    provenance: Dict[str, Any]
    value: Dict[str, Any] = Field(default_factory=dict)
