"""
Unified label semantics reference (documentation constants — not a silent relabeler).

See docs/ML_V2_LABEL_HARMONISATION.md for human-readable workflow.
"""

from __future__ import annotations

from typing import Any, Dict

SEGMENTATION_OIL = {
    "unified_value": 1,
    "meaning": "confirmed or source-labelled oil slick pixels",
    "maps_from": {
        "REAL_S1_V1_oil": "foreground==1 in mask TIFF",
        "GlobalOSD_positive": "use mask when pixel mask exists; else image-level positive only",
        "SOS_corrected": "preserve original mask values; map to 1 only when source docs say oil",
    },
}

SEGMENTATION_BACKGROUND = {
    "unified_value": 0,
    "meaning": "non-oil / sea background",
    "forbidden_assumptions": [
        "image-level negative does NOT imply pixel-level look-alike mask",
        "all-zero REAL_S1 no_oil/lookalike masks are class identity, not missing labels",
    ],
}

PATCH_CLASSIFICATION = {
    "oil_vs_lookalike_vs_clean": "separate supervision head / dataset from segmentation",
    "never_merge_into_pixel_mask_without_evidence": True,
}

LABEL_PROVENANCE_LEVELS = [
    "SOURCE_PUBLISHED",
    "HUMAN_VERIFIED",
    "AUTOMATED_CANDIDATE",
    "UNLABELED",
]

def schema_snapshot() -> Dict[str, Any]:
    return {
        "segmentation_oil": SEGMENTATION_OIL,
        "segmentation_background": SEGMENTATION_BACKGROUND,
        "patch_classification": PATCH_CLASSIFICATION,
        "provenance_levels": LABEL_PROVENANCE_LEVELS,
    }
