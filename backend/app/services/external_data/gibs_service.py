"""NASA GIBS WMS helpers for MapLibre raster overlays."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import httpx

from app.core.config import settings

WMS_BASE = "https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi"

# Maritime-relevant contextual layers (not SAR)
DEFAULT_LAYERS: List[Dict[str, str]] = [
    {
        "id": "MODIS_Terra_CorrectedReflectance_TrueColor",
        "title": "MODIS Terra true colour",
        "description": "Daily corrected reflectance — contextual ocean/weather (not SAR).",
    },
    {
        "id": "VIIRS_SNPP_CorrectedReflectance_TrueColor",
        "title": "VIIRS SNPP true colour",
        "description": "VIIRS daytime reflectance — contextual (not SAR).",
    },
]


def list_layers() -> List[Dict[str, str]]:
    if not settings.NASA_GIBS_ENABLED:
        return []
    return DEFAULT_LAYERS


def tile_bounds_3857(z: int, x: int, y: int, tile_size: int = 256) -> Tuple[float, float, float, float]:
    origin = tile_size * (2**z)
    west = x * tile_size / origin * 360.0 - 180.0
    east = (x + 1) * tile_size / origin * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * y / (2**z)
    north = math.degrees(math.atan(math.sinh(n)))
    n2 = math.pi - 2.0 * math.pi * (y + 1) / (2**z)
    south = math.degrees(math.atan(math.sinh(n2)))
    return west, south, east, north


def fetch_wms_tile(layer: str, time: str, z: int, x: int, y: int) -> bytes:
    if not settings.NASA_GIBS_ENABLED:
        raise RuntimeError("GIBS disabled")
    west, south, east, north = tile_bounds_3857(z, x, y)
  # EPSG:3857 bounding box for WMS 1.3.0 with CRS axis order (northing,easting)
    bbox = f"{south},{west},{north},{east}"
    params = {
        "SERVICE": "WMS",
        "REQUEST": "GetMap",
        "VERSION": "1.3.0",
        "LAYERS": layer,
        "STYLES": "",
        "CRS": "EPSG:3857",
        "BBOX": bbox,
        "WIDTH": "256",
        "HEIGHT": "256",
        "FORMAT": "image/jpeg",
        "TIME": time,
    }
    with httpx.Client(timeout=30.0) as client:
        r = client.get(WMS_BASE, params=params)
        r.raise_for_status()
        return r.content
