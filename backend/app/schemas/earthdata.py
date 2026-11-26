from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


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
    max_results: Optional[int] = None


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
