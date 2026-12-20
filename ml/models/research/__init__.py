"""Modular REAL_S1 research models (V2). B0 remains ``ml.models.unet.UNetBaseline``."""

from ml.models.research.factory import build_research_model, RESEARCH_VARIANTS
from ml.models.research.output_contract import ModelOutputContract, empty_model_output

__all__ = [
    "build_research_model",
    "RESEARCH_VARIANTS",
    "ModelOutputContract",
    "empty_model_output",
]