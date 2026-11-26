from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CantarellV3ExperimentalInfoResponse(BaseModel):
    model_id: str = ""
    model_version: str = ""
    experimental: bool = True
    status: str = "EXPERIMENTAL — CANTARELL-ADAPTED MODEL"
    checkpoint_sha256: Optional[str] = None
    input_requirements: Dict[str, Any] = Field(default_factory=dict)
    preprocessing: Dict[str, Any] = Field(default_factory=dict)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    disclaimer: str = ""
    error: Optional[str] = None


class CantarellV3SegmentationStats(BaseModel):
    foreground_pixel_fraction: float
    probability_min: float
    probability_max: float
    probability_mean: float


class CantarellV3ProbabilityMapPayload(BaseModel):
    shape: List[int]
    dtype: str = "float32"
    data_base64: str


class CantarellV3InferenceResponse(BaseModel):
    model_id: str
    model_version: str
    experimental: bool = True
    status: str = "EXPERIMENTAL — CANTARELL-ADAPTED MODEL"
    threshold: float
    processing_duration_ms: float
    output_shape: List[int]
    preprocessing: Dict[str, Any]
    provenance: Dict[str, Any]
    disclaimer: str
    segmentation: CantarellV3SegmentationStats
    visualization: Optional[Dict[str, str]] = None
    probability_map: Optional[CantarellV3ProbabilityMapPayload] = None
