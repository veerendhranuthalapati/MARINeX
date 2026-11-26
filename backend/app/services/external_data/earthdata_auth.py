"""Earthdata credential helpers (server-side only)."""

from __future__ import annotations

import os
from typing import Optional, Tuple

from app.core.config import settings


def auth_configured() -> bool:
    if settings.EARTHDATA_TOKEN.strip():
        return True
    return bool(settings.EARTHDATA_USERNAME.strip() and settings.EARTHDATA_PASSWORD.strip())


def apply_netrc_env() -> None:
    """Harmony/HyP3 may read .netrc; optionally set env used by some SDKs."""
    if settings.EARTHDATA_USERNAME and settings.EARTHDATA_PASSWORD:
        os.environ.setdefault("EDL_USERNAME", settings.EARTHDATA_USERNAME)
        os.environ.setdefault("EDL_PASSWORD", settings.EARTHDATA_PASSWORD)
    if settings.EARTHDATA_TOKEN:
        os.environ.setdefault("EARTHDATA_TOKEN", settings.EARTHDATA_TOKEN)


def hyp3_credentials() -> Optional[Tuple[str, str]]:
    if not settings.EARTHDATA_USERNAME or not settings.EARTHDATA_PASSWORD:
        return None
    return settings.EARTHDATA_USERNAME, settings.EARTHDATA_PASSWORD
