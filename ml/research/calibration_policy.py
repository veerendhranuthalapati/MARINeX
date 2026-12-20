"""Decision policy separation for segmentation vs acceptance vs review thresholds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DecisionThresholds:
    segmentation_proposal: float = 0.5
    oil_acceptance: float = 0.7
    lookalike_candidate_confidence: float = 0.5
    uncertainty_review: float = 0.35
    calibration_version: str = "NOT_FITTED"
    preprocessing_version: str = "P0"


@dataclass
class SelectivePredictionSummary:
    coverage: float
    accuracy_at_coverage: float
    ambiguous_region_rate: float