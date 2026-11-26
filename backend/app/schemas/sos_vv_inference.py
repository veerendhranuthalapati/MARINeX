from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SosVvExperimentalInfoResponse(BaseModel):
    model_id: str = ""
    model_version: str = ""
    experimental: bool = True
    status: str = "EXPERIMENTAL"
    checkpoint_sha256: Optional[str] = None
    input_requirements: Dict[str, Any] = Field(default_factory=dict)
    preprocessing: Dict[str, Any] = Field(default_factory=dict)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class SosVvSegmentationStats(BaseModel):
    foreground_pixel_fraction: float
    probability_min: float
    probability_max: float
    probability_mean: float


class SosVvProbabilityMapPayload(BaseModel):
    shape: List[int]
    dtype: str = "float32"
    data_base64: str


class SosVvInferenceResponse(BaseModel):
    model_id: str
    model_version: str
    experimental: bool = True
    status: str = "EXPERIMENTAL"
    threshold: float
    processing_duration_ms: float
    output_shape: List[int]
    preprocessing: Dict[str, Any]
    provenance: Dict[str, Any]
    disclaimer: str
    segmentation: SosVvSegmentationStats
    visualization: Optional[Dict[str, str]] = None
    probability_map: Optional[SosVvProbabilityMapPayload] = None
