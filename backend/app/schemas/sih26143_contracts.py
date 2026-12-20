"""
Versioned SIH26143 domain contracts (v1.0.0).

Aligns backend, pipeline orchestration, and API documentation. Field names mirror
``docs/SIH26143_DATA_CONTRACTS.md``.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


CONTRACT_VERSION = "1.0.0"


class GeoreferencingStatus(str, Enum):
    GEOLOCATED = "GEOLOCATED"
    NON_GEOLOCATED = "NON_GEOLOCATED"
    AFFINE_WITHOUT_CRS = "AFFINE_WITHOUT_CRS"


class SimulationType(str, Enum):
    FORECAST = "FORECAST"
    HINDCAST = "HINDCAST"


class HumanReviewStatus(str, Enum):
    UNREVIEWED = "UNREVIEWED"
    UNDER_REVIEW = "UNDER_REVIEW"
    SUPPORTED_FOR_FURTHER_INVESTIGATION = "SUPPORTED_FOR_FURTHER_INVESTIGATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    DISMISSED = "DISMISSED"


class SatelliteObservationContract(BaseModel):
    contract_version: str = CONTRACT_VERSION
    observation_id: str
    source: str
    sensor: str
    acquisition_time_utc: Optional[datetime] = None
    scene_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geometry: Optional[Dict[str, Any]] = None
    crs: Optional[str] = None
    pixel_spacing_m: Optional[float] = None
    georeferencing_status: GeoreferencingStatus = GeoreferencingStatus.NON_GEOLOCATED
    polarization_channels: List[str] = Field(default_factory=list)
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    source_file_reference: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class SpillDetectionContract(BaseModel):
    contract_version: str = CONTRACT_VERSION
    detection_id: str
    observation_id: str
    model_name: str
    model_version: str
    model_checkpoint_id: Optional[str] = None
    probability_map_reference: Optional[str] = None
    binary_mask_reference: Optional[str] = None
    predicted_class: str = "oil_slick_candidate"
    confidence: float = Field(ge=0.0, le=1.0)
    threshold: float
    uncertainty: Optional[float] = None
    detection_time: datetime
    calibration_note: str = (
        "Model score is not a calibrated probability of pollution without validation."
    )


class SpillCharacterizationContract(BaseModel):
    contract_version: str = CONTRACT_VERSION
    characterization_id: str
    detection_id: str
    pixel_area: Optional[int] = None
    physical_area_m2: Optional[float] = None
    perimeter_m: Optional[float] = None
    centroid: Optional[List[float]] = None
    bounding_box: Optional[List[float]] = None
    major_axis: Optional[float] = None
    minor_axis: Optional[float] = None
    orientation: Optional[float] = None
    elongation: Optional[float] = None
    compactness: Optional[float] = None
    connected_component_count: int = 0
    segmentation_confidence: Optional[float] = None
    measurement_quality: str = "UNKNOWN"
    limitations: List[str] = Field(default_factory=list)
    age_estimate_hours: Optional[float] = None
    age_estimate_note: Optional[str] = None


class VesselCandidateContract(BaseModel):
    contract_version: str = CONTRACT_VERSION
    candidate_id: str
    incident_id: str
    mmsi: int
    vessel_name: Optional[str] = None
    possible_origin_time_window: Optional[List[datetime]] = None
    minimum_origin_distance_km: Optional[float] = None
    trajectory_compatibility: Optional[float] = None
    temporal_compatibility: Optional[float] = None
    spatial_compatibility: Optional[float] = None
    behavioural_features: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[str] = Field(default_factory=list)
    component_scores: Dict[str, float] = Field(default_factory=dict)
    final_score: float = Field(ge=0.0, le=100.0)
    score_version: str = "sih_v1"
    uncertainty: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)
    human_review_status: HumanReviewStatus = HumanReviewStatus.UNREVIEWED
    investigative_compatibility_label: str = "Investigative compatibility score (not liability)"


class PipelineStepStatus(BaseModel):
    step: str
    status: str
    error: Optional[str] = None
    artifact_refs: Dict[str, str] = Field(default_factory=dict)