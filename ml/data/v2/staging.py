"""
Isolated storage layout for REAL_S1_V2 pilot acquisitions and external expansions.

Never writes into REAL_S1_V1 raw/processed trees or modifies V1 manifests.
"""

from __future__ import annotations

import os
from pathlib import Path

V2_DATASET_ID = "REAL_S1_V2_STAGING"
V2_VERSION = "0.1.0-pilot"


def data_root() -> Path:
    root = os.environ.get("MARINEX_DATA_ROOT")
    if root:
        return Path(root).expanduser().resolve()
    return Path.home() / "marinex_data"


def v2_staging_root() -> Path:
    return data_root() / "staging" / "real_s1_v2"


def ensure_v2_staging_layout() -> Path:
    root = v2_staging_root()
    for sub in (
        "asf/catalog",
        "asf/granules",
        "asf/metadata",
        "hyp3/jobs",
        "hyp3/products",
        "hyp3/compatibility",
        "oscar/subsets",
        "oscar/metadata",
        "labels/pending",
        "labels/provenance",
        "registry",
        "reports",
        "annotation_queue",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root
