"""External NASA/ASF artifact paths under MARINEX_DATA_ROOT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import os


def data_root() -> Path:
    env = os.environ.get("MARINEX_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / "marinex_data"


def ensure_external_layout() -> Path:
    root = data_root()
    for sub in (
        "external/asf/acquisitions",
        "external/asf/metadata",
        "external/hyp3/jobs",
        "external/hyp3/products",
        "external/oscar/raw",
        "external/oscar/subsets",
        "external/oscar/metadata",
        "external/harmony/requests",
        "external/harmony/results",
        "external/gibs/cache",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def download_index_path() -> Path:
    p = ensure_external_layout() / "external/asf/metadata/downloads.json"
    if not p.exists():
        p.write_text("[]", encoding="utf-8")
    return p


def load_download_index() -> List[Dict[str, Any]]:
    p = download_index_path()
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_download_index(entries: List[Dict[str, Any]]) -> None:
    p = download_index_path()
    p.write_text(json.dumps(entries, indent=2), encoding="utf-8")
