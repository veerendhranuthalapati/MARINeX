"""
MARINeX real-data storage layout (REAL_S1_V1 + MARINECADASTRE_AIS_V1).

Everything large must remain OUTSIDE the git repository. The data root is
resolved from the MARINEX_DATA_ROOT environment variable; otherwise it falls
back to <home>/marinex_data.

Layout:

    $MARINEX_DATA_ROOT/
        raw/
            sentinel1/            # Zenodo archive downloads + subset extractions
            ais/                  # MarineCadastre AIS source files
        processed/
            sentinel1/            # tiles / normalized arrays (cache)
            ais/                  # cleaned + partitioned parquet
        manifests/                # zenodo record json, inventory caches
        cache/                    # transient (7z partials, headers)
"""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    root = os.environ.get("MARINEX_DATA_ROOT")
    if root:
        return Path(root).expanduser().resolve()
    return Path.home() / "marinex_data"


def ensure_layout() -> Path:
    root = data_root()
    for sub in (
        "raw/sentinel1",
        "raw/locked_holdout",
        "raw/ais",
        "processed/sentinel1/cache",
        "processed/sentinel1/work",
        "processed/sentinel1/quarantine",
        "processed/ais/partitions",
        "manifests/zenodo",
        "cache",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def rel(path: Path) -> str:
    """Return a posix-style path relative to MARINEX_DATA_ROOT (portable)."""
    return path.relative_to(data_root()).as_posix()


def abspath(rel_path: str | Path) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return data_root() / p