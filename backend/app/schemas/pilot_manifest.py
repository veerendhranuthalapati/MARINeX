"""Partial manifest for one real-world pilot. Missing stages stay null."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TimeWindow(BaseModel):
    earliest_utc: Optional[str] = None
    latest_utc: Optional[str] = None
    uncertainty_minutes: Optional[float] = None


class ResponsibleVessel(BaseModel):
    name: Optional[str] = None
    imo: Optional[int] = None
    mmsi: Optional[int] = None
    imo_present_in_ais_messages: bool = False
    identity_sources: List[str] = Field(default_factory=list)


class SatelliteRecord(BaseModel):
    platform: str = "Sentinel-1"
    product_id: Optional[str] = None
    acquisition_start_utc: Optional[str] = None
    acquisition_stop_utc: Optional[str] = None
    crs: Optional[str] = None
    georeferenced: bool = False
    polarizations: List[str] = Field(default_factory=list)
    backscatter_units: Optional[str] = None
    raw_product_path: Optional[str] = None
    processed_product_path: Optional[str] = None


class SpillGeometryRecord(BaseModel):
    path: Optional[str] = None
    crs: str = "EPSG:4326"
    provenance: Optional[str] = None
    human_reviewed: bool = False


class AISRecord(BaseModel):
    provider: Optional[str] = None
    coverage_start_utc: Optional[str] = None
    coverage_end_utc: Optional[str] = None
    track_count: int = 0
    observation_count: int = 0
    responsible_vessel_track_available: bool = False
    license_status: Optional[str] = None
    parquet_dir: Optional[str] = None
    sample_csv_used: bool = False


class EnvironmentRecord(BaseModel):
    provider: Optional[str] = None
    dataset: Optional[str] = None
    time_resolution: Optional[str] = None
    variables: List[str] = Field(default_factory=list)
    status: str = "NOT_ACQUIRED"


class ProvenanceRecord(BaseModel):
    sources: List[str] = Field(default_factory=list)
    licenses: List[str] = Field(default_factory=list)
    checksums_verified: bool = False


class PilotManifest(BaseModel):
    pilot_id: str
    incident_id: str
    incident_name: str
    country: str
    event_time: TimeWindow = Field(default_factory=TimeWindow)
    responsible_vessel: ResponsibleVessel = Field(default_factory=ResponsibleVessel)
    satellite: SatelliteRecord = Field(default_factory=SatelliteRecord)
    spill_geometry: SpillGeometryRecord = Field(default_factory=SpillGeometryRecord)
    ais: AISRecord = Field(default_factory=AISRecord)
    wind: EnvironmentRecord = Field(default_factory=EnvironmentRecord)
    currents: EnvironmentRecord = Field(default_factory=EnvironmentRecord)
    provenance: ProvenanceRecord = Field(default_factory=ProvenanceRecord)
    blocked_stages: List[str] = Field(default_factory=list)
    notes: Dict[str, Any] = Field(default_factory=dict)
