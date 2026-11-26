"""OSCAR ocean current extraction from Harmony/NetCDF subsets."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.services.external_data.harmony_service import submit_oscar_subset


def _speed_dir(u: float, v: float) -> Tuple[float, float]:
    speed = math.sqrt(u * u + v * v)
    direction = (math.degrees(math.atan2(u, v)) + 360.0) % 360.0
    return speed, direction


def read_currents_from_netcdf(path: Path, lat: float, lon: float) -> Dict[str, Any]:
    import xarray as xr

    ds = xr.open_dataset(path)
    try:
        u_var = ds["u"]
        v_var = ds["v"]
        u_point = float(u_var.sel(lat=lat, lon=lon, method="nearest").values)
        v_point = float(v_var.sel(lat=lat, lon=lon, method="nearest").values)
        if np.isnan(u_point) or np.isnan(v_point):
            raise ValueError("NaN current at requested point (land or missing)")
        speed, direction = _speed_dir(u_point, v_point)
        return {
            "u_component_mps": u_point,
            "v_component_mps": v_point,
            "speed_mps": speed,
            "direction_deg": direction,
            "units": "m/s",
            "dataset": settings.NASA_OSCAR_SHORT_NAME,
            "collection_id": settings.NASA_OSCAR_COLLECTION_ID,
            "product_quality": "NRT",
            "spatial_resolution_deg": 0.25,
            "caution": "OSCAR grid is 0.25° — coastal precision is limited.",
            "source_file": str(path),
        }
    finally:
        ds.close()


def fetch_point_currents(
    lat: float,
    lon: float,
    when: datetime,
    buffer_deg: float = 0.5,
) -> Dict[str, Any]:
    subset = submit_oscar_subset(
        west=lon - buffer_deg,
        south=lat - buffer_deg,
        east=lon + buffer_deg,
        north=lat + buffer_deg,
        time_start=when,
        variables=["u", "v"],
    )
    path = subset.get("local_result_path")
    if not path:
        raise RuntimeError(subset.get("status") or "Harmony did not return a local NetCDF path")
    currents = read_currents_from_netcdf(Path(path), lat, lon)
    meta_path = Path(path).with_suffix(".meta.json")
    meta_path.write_text(json.dumps({**subset, **currents}, indent=2), encoding="utf-8")
    return {**currents, "harmony_request_id": subset["id"], "retrieved_at": subset["submitted_at"]}


def vector_grid_from_netcdf(path: Path, max_points: int = 80) -> List[Dict[str, float]]:
    import xarray as xr

    ds = xr.open_dataset(path)
    try:
        lats = ds["lat"].values
        lons = ds["lon"].values
        u = ds["u"].values
        v = ds["v"].values
        pts: List[Dict[str, float]] = []
        step = max(1, int(math.sqrt(max_points)))
        for i in range(0, len(lats), step):
            for j in range(0, len(lons), step):
                uu, vv = float(u[i, j]), float(v[i, j])
                if np.isnan(uu) or np.isnan(vv):
                    continue
                pts.append({"lat": float(lats[i]), "lon": float(lons[j]), "u": uu, "v": vv})
                if len(pts) >= max_points:
                    return pts
        return pts
    finally:
        ds.close()
