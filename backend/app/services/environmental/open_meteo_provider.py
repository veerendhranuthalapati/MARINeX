"""
Open-Meteo Historical Weather & Marine Provider (optional public archive fallback).

Queries historical hourly 10m wind (archive-api.open-meteo.com) and marine wave/current
estimates (marine-api.open-meteo.com) for the exact historical incident window.
Never substitutes current weather for historical incidents.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from app.core.config import settings
from app.schemas.environment import EnvironmentalSnapshotResponse, OceanCurrentData, WaveData, WindData
from app.services.environmental.provider import EnvironmentalProvider


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class OpenMeteoMarineWindProvider(EnvironmentalProvider):
    """Historical hourly wind/wave/current provider via Open-Meteo Archive + Marine API."""

    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"

    def __init__(self, timeout_seconds: float = 15.0, client: Optional[httpx.Client] = None):
        self.timeout_seconds = timeout_seconds
        self._client = client

    def provider_id(self) -> str:
        return "open_meteo_historical_archive"

    def metadata(self) -> Dict[str, Any]:
        return {
            "provider": "Open-Meteo",
            "product_name": "ERA5-Land/IFS Historical Archive + Marine",
            "spatial_resolution_deg": 0.25,
            "temporal_resolution_hours": 1.0,
            "time_convention": "UTC",
            "units": {"wind": "m/s", "current": "m/s", "wave": "m"},
            "license": "CC BY 4.0 (non-commercial research / attribution required)",
            "enabled": settings.OPEN_METEO_ENABLED,
        }

    def get_conditions(
        self,
        lat: float,
        lon: float,
        timestamp: datetime,
        bbox: Optional[List[float]] = None,
    ) -> EnvironmentalSnapshotResponse:
        if not settings.OPEN_METEO_ENABLED and self._client is None:
            raise PermissionError("Open-Meteo adapter disabled (OPEN_METEO_ENABLED=false)")

        t_utc = _utc(timestamp)
        day_str = t_utc.strftime("%Y-%m-%d")
        hour_key = t_utc.strftime("%Y-%m-%dT%H:00")

        wind_params = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": day_str,
            "end_date": day_str,
            "hourly": "wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        marine_params = {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": day_str,
            "end_date": day_str,
            "hourly": "wave_height,wave_direction,wave_period,ocean_current_velocity,ocean_current_direction",
            "timezone": "UTC",
        }

        if self._client is not None:
            rw = self._client.get(self.ARCHIVE_URL, params=wind_params)
            rm = self._client.get(self.MARINE_URL, params=marine_params)
        else:
            with httpx.Client(timeout=self.timeout_seconds) as c:
                rw = c.get(self.ARCHIVE_URL, params=wind_params)
                rm = c.get(self.MARINE_URL, params=marine_params)

        rw.raise_for_status()
        wjson = rw.json().get("hourly", {})
        times = wjson.get("time", [])
        if hour_key not in times:
            raise ValueError(f"Open-Meteo wind archive missing UTC hour {hour_key}")
        idx = times.index(hour_key)
        ws = float(wjson["wind_speed_10m"][idx])
        wd = float(wjson["wind_direction_10m"][idx])
        # Meteorological wind direction is "from"; vector toward = wd + 180
        to_rad = math.radians((wd + 180.0) % 360.0)
        wu, wv = ws * math.sin(to_rad), ws * math.cos(to_rad)

        cu = cv = cs = cd = 0.0
        wave = None
        if rm.status_code == 200:
            mjson = rm.json().get("hourly", {})
            mtimes = mjson.get("time", [])
            if hour_key in mtimes:
                midx = mtimes.index(hour_key)
                c_vel = mjson.get("ocean_current_velocity", [None])[midx]
                c_dir = mjson.get("ocean_current_direction", [None])[midx]
                if c_vel is not None and c_dir is not None:
                    cs, cd = float(c_vel), float(c_dir)
                    crad = math.radians(cd)
                    cu, cv = cs * math.sin(crad), cs * math.cos(crad)
                wh = mjson.get("wave_height", [None])[midx]
                if wh is not None:
                    wave = WaveData(
                        significant_wave_height_m=float(wh),
                        peak_period_seconds=mjson.get("wave_period", [None])[midx],
                        mean_direction_deg=mjson.get("wave_direction", [None])[midx],
                    )

        return EnvironmentalSnapshotResponse(
            id=f"env_om_{int(t_utc.timestamp())}",
            timestamp=t_utc,
            latitude=lat,
            longitude=lon,
            wind=WindData(speed_mps=ws, direction_deg=wd, u_component_mps=round(wu, 4), v_component_mps=round(wv, 4)),
            ocean_current=OceanCurrentData(
                speed_mps=cs, direction_deg=cd, u_component_mps=round(cu, 4), v_component_mps=round(cv, 4)
            ),
            wave=wave,
            source="Open-Meteo Historical Archive + Marine",
            raw_data={"quality": "REANALYSIS_ARCHIVE", "metadata": self.metadata()},
            created_at=datetime.now(timezone.utc),
        )
