"""
Versioned domain contracts for End-to-End Vessel Identification,
AIS Trajectory Analysis, and Oil-Spill Source Attribution (v2.0).

Strictly preserves provenance, separates raw observations from model
hypotheses/interpolations, and enforces explicit uncertainty & abstention.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


ATTRIBUTION_CONTRACT_VERSION = "2.0.0"


class EventValidationTier(str, Enum):
    """Evidentiary tier of an upstream oil-spill event."""
    VERIFIED_INCIDENT = "VERIFIED_INCIDENT"
    HUMAN_REVIEWED_DETECTION = "HUMAN_REVIEWED_DETECTION"
    MODEL_CANDIDATE = "MODEL_CANDIDATE"
    UNVERIFIED_MODEL_DETECTION = "UNVERIFIED_MODEL_DETECTION"


class AbstentionReason(str, Enum):
    """Explicit abstention codes when evidence is insufficient for attribution."""
    NONE = "NONE"
    UNVERIFIED_UPSTREAM_DETECTION = "UNVERIFIED_UPSTREAM_DETECTION"
    MISSING_GEOREFERENCING = "MISSING_GEOREFERENCING"
    MISSING_ACQUISITION_TIME = "MISSING_ACQUISITION_TIME"
    NO_AIS_COVERAGE = "NO_AIS_COVERAGE"
    AIS_TRACKS_RESTRICTED = "AIS_TRACKS_RESTRICTED"
    DRIFT_UNAVAILABLE = "DRIFT_UNAVAILABLE"
    NO_CANDIDATE_IN_WINDOW = "NO_CANDIDATE_IN_WINDOW"
    WEAK_EVIDENCE_ONLY = "WEAK_EVIDENCE_ONLY"
    AMBIGUOUS_TIED_CANDIDATES = "AMBIGUOUS_TIED_CANDIDATES"


class SatelliteAcquisitionMeta(BaseModel):
    platform: Optional[str] = None
    sensor: Optional[str] = None
    product_id: Optional[str] = None
    acquisition_start_utc: Optional[datetime] = None
    acquisition_end_utc: Optional[datetime] = None
    acquisition_center_utc: Optional[datetime] = None
    timestamp_precision_seconds: Optional[float] = None
    timezone_utc: str = "UTC"
    polarization_channels: List[str] = Field(default_factory=list)
    incidence_angle_deg: Optional[float] = None
    orbit_direction: Optional[str] = None
    absolute_orbit_number: Optional[int] = None
    raster_width_px: Optional[int] = None
    raster_height_px: Optional[int] = None
    pixel_spacing_m: Optional[float] = None
    crs: Optional[str] = None
    geotransform: Optional[List[float]] = None
    georeferenced: bool = False
    geolocation_uncertainty_m: Optional[float] = None
    source_provenance: str = ""


class SpillGeometryMeta(BaseModel):
    crs: str = "EPSG:4326"
    geometry_geojson: Optional[Dict[str, Any]] = None
    pixel_geometry: Optional[Dict[str, Any]] = None
    centroid: Optional[List[float]] = None  # [lon, lat]
    bounding_box: Optional[List[float]] = None  # [min_lon, min_lat, max_lon, max_lat]
    area_km2: Optional[float] = None
    perimeter_km: Optional[float] = None
    compactness: Optional[float] = None
    major_axis_km: Optional[float] = None
    minor_axis_km: Optional[float] = None
    orientation_deg: Optional[float] = None
    fragment_count: int = 0
    fragment_geometries: List[Dict[str, Any]] = Field(default_factory=list)
    coastline_distance_km: Optional[float] = None
    infrastructure_distance_km: Optional[float] = None


class DetectionUncertainty(BaseModel):
    mean_score: Optional[float] = None
    median_score: Optional[float] = None
    q25_score: Optional[float] = None
    q75_score: Optional[float] = None
    q90_score: Optional[float] = None
    mask_stability: Optional[float] = None
    model_checkpoint_id: Optional[str] = None
    threshold_used: Optional[float] = None
    upstream_method: str = "UNKNOWN"
    calibrated: bool = False
    human_validated: bool = False
    score_label: str = "Unvalidated model score (not a calibrated pollution probability)"


class SpillAgeHypothesis(BaseModel):
    hypothesis_id: str
    min_age_hours: float = Field(..., ge=0.0)
    plausible_age_hours: float = Field(..., ge=0.0)
    max_age_hours: float = Field(..., ge=0.0)
    method: str = "configurable_hypothesis"
    uncertainty_hours: float = Field(0.0, ge=0.0)


class SpillEventContract(BaseModel):
    contract_version: str = ATTRIBUTION_CONTRACT_VERSION
    event_id: str
    scene_id: Optional[str] = None
    slick_id: Optional[str] = None
    source_record: Optional[str] = None
    source_product: Optional[str] = None
    model_run_id: Optional[str] = None
    detection_timestamp_utc: Optional[datetime] = None
    review_status: str = "UNREVIEWED"
    event_validation_tier: EventValidationTier = EventValidationTier.UNVERIFIED_MODEL_DETECTION
    event_confidence: float = Field(0.0, ge=0.0, le=1.0)
    event_type: str = "SUSPECTED_OIL_SPILL"
    event_notes: str = ""
    acquisition: SatelliteAcquisitionMeta = Field(default_factory=SatelliteAcquisitionMeta)
    geometry: SpillGeometryMeta = Field(default_factory=SpillGeometryMeta)
    detection_uncertainty: DetectionUncertainty = Field(default_factory=DetectionUncertainty)
    age_hypotheses: List[SpillAgeHypothesis] = Field(default_factory=list)


class AISObservationContract(BaseModel):
    mmsi: int
    imo: Optional[int] = None
    vessel_name: Optional[str] = None
    callsign: Optional[str] = None
    latitude: float
    longitude: float
    timestamp_utc: datetime
    sog_knots: Optional[float] = None
    cog_degrees: Optional[float] = None
    true_heading_degrees: Optional[float] = None
    nav_status: Optional[str] = None
    rate_of_turn: Optional[float] = None
    position_accuracy: Optional[int] = None
    raim_flag: Optional[bool] = None
    ais_message_type: Optional[int] = None
    source_provider: str = "unknown"
    original_record_id: Optional[str] = None
    reception_timestamp_utc: Optional[datetime] = None
    quality_flags: List[str] = Field(default_factory=list)


class VesselIdentityContract(BaseModel):
    vessel_id: str
    mmsi: int
    imo: Optional[int] = None
    vessel_name: str = "Unknown"
    callsign: Optional[str] = None
    vessel_type: str = "Unknown"
    ship_category: Optional[str] = None
    length_m: Optional[float] = None
    beam_m: Optional[float] = None
    draught_m: Optional[float] = None
    destination: Optional[str] = None
    reported_nav_status: Optional[str] = None
    flag: str = "Unknown"
    registry_info: Dict[str, Any] = Field(default_factory=dict)
    vessel_class: Optional[str] = None
    gross_tonnage: Optional[float] = None
    deadweight_tonnage: Optional[float] = None
    year_built: Optional[int] = None
    data_source: str = "unknown"
    valid_from_utc: Optional[datetime] = None
    valid_to_utc: Optional[datetime] = None
    identity_confidence: float = Field(0.5, ge=0.0, le=1.0)
    identity_conflicts: List[str] = Field(default_factory=list)


class ReconstructedPointContract(BaseModel):
    timestamp_utc: datetime
    latitude: float
    longitude: float
    sog_knots: Optional[float] = None
    cog_degrees: Optional[float] = None
    true_heading_degrees: Optional[float] = None
    is_interpolated: bool = False
    time_gap_seconds: Optional[float] = None
    interpolation_method: Optional[str] = None
    position_uncertainty_m: float = 50.0
    quality_flags: List[str] = Field(default_factory=list)
    source_provider: str = "unknown"


class TrackSegmentContract(BaseModel):
    segment_id: str
    vessel_id: str
    mmsi: int
    start_time_utc: datetime
    end_time_utc: datetime
    message_count: int
    interpolated_count: int = 0
    duration_seconds: float
    max_time_gap_seconds: float
    mean_speed_knots: Optional[float] = None
    median_speed_knots: Optional[float] = None
    max_speed_knots: Optional[float] = None
    track_length_km: float = 0.0
    bounding_box: Optional[List[float]] = None
    quality_score: float = Field(0.0, ge=0.0, le=1.0)
    break_reason: Optional[str] = None
    points: List[ReconstructedPointContract] = Field(default_factory=list)


class SevenFactorBreakdown(BaseModel):
    spatial_compatibility: float = Field(0.0, ge=0.0, le=100.0)
    temporal_compatibility: float = Field(0.0, ge=0.0, le=100.0)
    drift_compatibility: Optional[float] = Field(None, ge=0.0, le=100.0)
    ais_data_quality: float = Field(0.0, ge=0.0, le=100.0)
    movement_characteristics: float = Field(0.0, ge=0.0, le=100.0)
    sar_ais_correspondence: Optional[float] = Field(None, ge=0.0, le=100.0)
    vessel_identity_reliability: float = Field(0.0, ge=0.0, le=100.0)


class CandidateAttributionContract(BaseModel):
    candidate_id: str
    event_id: str
    vessel_id: str
    mmsi: int
    imo: Optional[int] = None
    vessel_name: str
    vessel_type: str
    flag: str = "Unknown"
    rank: int
    ranking_score: float = Field(..., ge=0.0, le=100.0)
    score_label: str = "Investigative ranking score (not probability of guilt or causation)"
    uncertainty_tier: str = "HIGH_UNCERTAINTY"
    confidence_tier: str = "LOW"
    closest_approach_km: Optional[float] = None
    time_of_closest_approach_utc: Optional[datetime] = None
    cpa_is_interpolated: bool = False
    time_offset_minutes: Optional[float] = None
    dwell_in_origin_minutes: float = 0.0
    track_coverage_ratio: float = 0.0
    drift_overlap_score: Optional[float] = None
    sar_match_status: str = "NOT_AVAILABLE"
    components: SevenFactorBreakdown
    raw_metrics: Dict[str, Any] = Field(default_factory=dict)
    positive_evidence: List[str] = Field(default_factory=list)
    contradictory_evidence: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)


class AttributionRunContract(BaseModel):
    contract_version: str = ATTRIBUTION_CONTRACT_VERSION
    run_id: str
    event_id: str
    slick_id: Optional[str] = None
    algorithm_version: str = "attr_v2.0"
    config_hash: str
    ais_providers_used: List[str] = Field(default_factory=list)
    env_providers_used: List[str] = Field(default_factory=list)
    ais_query_start_utc: Optional[datetime] = None
    ais_query_end_utc: Optional[datetime] = None
    ais_query_bbox: Optional[List[float]] = None
    ais_coverage_status: str = "UNKNOWN"
    drift_status: str = "UNKNOWN"
    conclusion: str = "ABSTAINED"
    abstention_reason: AbstentionReason = AbstentionReason.NONE
    conclusion_detail: str = ""
    candidates: List[CandidateAttributionContract] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(from_attributes=True)
