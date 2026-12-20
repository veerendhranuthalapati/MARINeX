"""Human-reviewed hard-negative export (no auto-promotion to ground truth)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional


REVIEW_LABELS = ("OIL", "LOOKALIKE", "CLEAN_BACKGROUND", "UNKNOWN", "NEEDS_EXPERT_REVIEW")


@dataclass
class HardNegativeCandidate:
    scene_id: str
    patch_xy: tuple[int, int]
    model_probability: float
    suggested_category: str
    reviewer_decision: Optional[str] = None
    reviewer_confidence: Optional[float] = None
    annotation_provenance: str = "model_mined_train_oof"
    split_source: str = "TRAIN"


def export_review_pack(candidates: List[HardNegativeCandidate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(c) for c in candidates]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def validate_reviewer_label(label: str) -> None:
    if label not in REVIEW_LABELS:
        raise ValueError("invalid reviewer label: %s" % label)