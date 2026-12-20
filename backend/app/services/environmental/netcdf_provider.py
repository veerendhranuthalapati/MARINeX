"""
Local NetCDF Met-Ocean Forcing Reader (ERA5 / CMEMS / OSCAR NetCDF).

Reads gridded historical wind and ocean-current fields via xarray with explicit
bounds/NaN checks and full dataset provenance. Never fabricates missing grid cells.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.schemas.environment import EnvironmentalSnapshotResponse, OceanCurrentData, WindData
from app.services.environmental.provider import EnvironmentalProvider


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _speed_dir(u: float, v: float) -> Tuple[float, float]:
    return math.hypot(u, v), (math.degrees(math.atan2(u, v)) + 360.0) % 360.0


class NetCDFEnvironmentalProvider(EnvironmentalProvider):
    """Historical NetCDF met-ocean provider with space-time interpolation."""

    def __init__(
        self,
        nc_path: Path,
        *,
        provider_name: str = "local_netcdf_reanalysis",
        product_name: str = "ERA5/CMEMS NetCDF",
        license_info: str = "Dataset-specific research/operational license",
        spatial_resolution_deg: Optional[float] = 0.25,
        temporal_resolution_hours: Optional[float] = 1.0,
    ):
        self.nc_path = Path(nc_path)
        self.provider_name = provider_name
        self.product_name = product_name
        self.license_info = license_info
        self.spatial_resolution_deg = spatial_resolution_deg
        self.temporal_resolution_hours = temporal_resolution_hours

    def provider_id(self) -> str:
        return self.provider_name

    def metadata(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "product_name": self.product_name,
            "path": str(self.nc_path),
            "spatial_resolution_deg": self.spatial_resolution_deg,
            "temporal_resolution_hours": self.temporal_resolution_hours,
            "time_convention": "UTC",
            "units": "m/s",
            "interpolation_method": "nearest_with_bounds_check",
            "missing_data_behavior": "explicit_error_no_fabrication",
            "license": self.license_info,
            "available": self.nc_path.is_file(),
        }

    def get_conditions(
        self,
        lat: float,
        lon: float,
        timestamp: datetime,
        bbox: Optional[List[float]] = None,
    ) -> EnvironmentalSnapshotResponse:
        if not self.nc_path.is_file():
            raise FileNotFoundError(f"NetCDF file not found: {self.nc_path}")

        import xarray as xr

        t_utc = _utc(timestamp).replace(tzinfo=None)
        ds = xr.open_dataset(self.nc_path)
        try:
            lat_name = next((c for c in ("latitude", "lat") if c in ds.coords), None)
            lon_name = next((c for c in ("longitude", "lon") if c in ds.coords), None)
            time_name = next((c for c in ("time", "valid_time") if c in ds.coords), None)
            if not lat_name or not lon_name or not time_name:
                raise ValueError("NetCDF missing latitude, longitude, or time coordinates")
            if not math.isfinite(lat) or not math.isfinite(lon) or not -90 <= lat <= 90 or not -180 <= lon <= 360:
                raise ValueError("Requested coordinates must be finite and within geographic range")

            coordinates = {}
            for name in (lat_name, lon_name):
                values = np.asarray(ds.coords[name].values)
                if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
                    raise ValueError(f"Invalid NetCDF coordinate: {name}")
                coordinates[name] = values
            lon_values = coordinates[lon_name]
            selected_lon = lon + 360 if lon < 0 and lon >= -180 and lon_values.min() >= 0 and lon_values.max() > 180 else lon
            for name, value in ((lat_name, lat), (lon_name, selected_lon)):
                values = coordinates[name]
                if value < values.min() or value > values.max():
                    raise ValueError(f"Requested {name} is outside NetCDF coverage")
            times = np.asarray(ds.coords[time_name].values)
            if times.ndim != 1 or not times.size or not np.issubdtype(times.dtype, np.datetime64) or np.isnat(times).any():
                raise ValueError("Invalid NetCDF time coordinate")
            requested_time = np.datetime64(t_utc)
            if requested_time < times.min() or requested_time > times.max():
                raise ValueError("Requested time is outside NetCDF coverage")
            sel_kwargs: Dict[str, Any] = {lat_name: lat, lon_name: selected_lon, time_name: requested_time}

            pt = ds.sel(sel_kwargs, method="nearest")
            wu = self._pick_var(pt, ("u10", "wind_u", "u_wind"))
            wv = self._pick_var(pt, ("v10", "wind_v", "v_wind"))
            cu = self._pick_var(pt, ("uo", "u", "current_u"))
            cv = self._pick_var(pt, ("vo", "v", "current_v"))

            missing = []
            if wu is None or wv is None:
                missing.append("wind (u10 and v10)")
            if cu is None or cv is None:
                missing.append("current (uo and vo)")
            if missing:
                raise ValueError(
                    "NetCDF is missing a complete "
                    + " and ".join(missing)
                    + " pair. The absent component is not filled with 0.0."
                )

            if not all(math.isfinite(x) for x in (wu, wv, cu, cv)):
                raise ValueError("Non-finite met-ocean grid cell (land mask or out of coverage)")

            ws, wd = _speed_dir(wu, wv)
            cs, cd = _speed_dir(cu, cv)
            return EnvironmentalSnapshotResponse(
                id=f"env_nc_{int(_utc(timestamp).timestamp())}",
                timestamp=_utc(timestamp),
                latitude=lat,
                longitude=lon,
                wind=WindData(speed_mps=ws, direction_deg=wd, u_component_mps=wu, v_component_mps=wv),
                ocean_current=OceanCurrentData(
                    speed_mps=cs, direction_deg=cd, u_component_mps=cu, v_component_mps=cv
                ),
                source=f"{self.provider_name} ({self.product_name})",
                raw_data={"quality": "OBSERVED_REANALYSIS", "metadata": self.metadata()},
                created_at=datetime.now(timezone.utc),
            )
        finally:
            ds.close()

    @staticmethod
    def _pick_var(ds_slice: Any, candidates: Tuple[str, ...]) -> Optional[float]:
        for name in candidates:
            if name in ds_slice.data_vars:
                val = float(np.asarray(ds_slice[name].values).squeeze())
                return val
        return None
