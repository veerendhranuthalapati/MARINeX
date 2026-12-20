import json
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from pathlib import Path
from app.core.config import settings
from app.schemas.environment import (
    EnvironmentalSnapshotResponse,
    WindData,
    OceanCurrentData,
    WaveData,
)
from app.services.external_data.earthdata_auth import auth_configured


class EnvironmentalService:
    """
    Environmental data service for surface ocean currents and winds.
    Provides data to drive drift simulation and trajectory hindcasting.
    Prepared for CMEMS (Copernicus Marine) and NOAA GFS/ERA5 API ingestion.
    """

    def __init__(self, samples_file: Optional[Path] = None):
        self.samples_file = samples_file or (settings.SAMPLES_DIR / "sample_environmental.json")

    def get_conditions_for_slick(
        self,
        slick_id: str,
        lat: float,
        lon: float,
        timestamp: datetime
    ) -> EnvironmentalSnapshotResponse:
        """
        Retrieve environmental conditions corresponding to slick coordinate and time.
        Reads from sample cache or generates calibrated atmospheric/oceanic baseline.
        """
        if self.samples_file.exists():
            try:
                with open(self.samples_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                snap = EnvironmentalSnapshotResponse(
                        id=f"env_{slick_id}_{timestamp.strftime('%Y%m%d%H%M')}",
                        slick_id=slick_id,
                        timestamp=timestamp,
                        latitude=lat,
                        longitude=lon,
                        wind=WindData(
                            speed_mps=data["wind"]["speed_mps"],
                            direction_deg=data["wind"]["direction_deg"],
                            u_component_mps=data["wind"]["u_component_mps"],
                            v_component_mps=data["wind"]["v_component_mps"],
                            gust_mps=data["wind"].get("gust_mps"),
                        ),
                        ocean_current=OceanCurrentData(
                            speed_mps=data["ocean_current"]["speed_mps"],
                            direction_deg=data["ocean_current"]["direction_deg"],
                            u_component_mps=data["ocean_current"]["u_component_mps"],
                            v_component_mps=data["ocean_current"]["v_component_mps"],
                            depth_meters=data["ocean_current"].get("depth_meters", 0.5),
                        ),
                        wave=WaveData(
                            significant_wave_height_m=data["wave"]["significant_wave_height_m"],
                            peak_period_seconds=data["wave"].get("peak_period_seconds"),
                            mean_direction_deg=data["wave"].get("mean_direction_deg"),
                        )
                        if "wave" in data
                        else None,
                        source="DEMO_SYNTHETIC_BASELINE",
                        raw_data={**data, "quality": "DEMO_FALLBACK"},
                        created_at=datetime.now(timezone.utc),
                )
                return snap
            except Exception:
                pass

        # Robust programmatic fallback for test/offline
        snap = EnvironmentalSnapshotResponse(
            id=f"env_default_{slick_id}",
            slick_id=slick_id,
            timestamp=timestamp,
            latitude=lat,
            longitude=lon,
            wind=WindData(
                speed_mps=5.4,
                direction_deg=240.0,
                u_component_mps=-4.68,
                v_component_mps=-2.70,
                gust_mps=7.2,
            ),
            ocean_current=OceanCurrentData(
                speed_mps=0.38,
                direction_deg=70.0,
                u_component_mps=0.357,
                v_component_mps=0.130,
                depth_meters=0.5,
            ),
            wave=WaveData(significant_wave_height_m=1.2, peak_period_seconds=6.5, mean_direction_deg=235.0),
            source="DEMO_SYNTHETIC_BASELINE",
            raw_data={"quality": "DEMO_FALLBACK"},
            created_at=datetime.now(timezone.utc),
        )
        return snap

    def _maybe_apply_oscar(
        self, snap: EnvironmentalSnapshotResponse, lat: float, lon: float, timestamp: datetime
    ) -> EnvironmentalSnapshotResponse:
        """Overlay OSCAR surface currents when enabled; wind forcing remains from the base snapshot."""
        if not (settings.NASA_OSCAR_ENABLED and settings.NASA_HARMONY_ENABLED and auth_configured()):
            return snap
        try:
            from app.services.external_data.oscar_service import fetch_point_currents

            currents = fetch_point_currents(lat, lon, timestamp)
            snap.ocean_current = OceanCurrentData(
                speed_mps=currents["speed_mps"],
                direction_deg=currents["direction_deg"],
                u_component_mps=currents["u_component_mps"],
                v_component_mps=currents["v_component_mps"],
                depth_meters=0.0,
            )
            snap.source = f"{snap.source} + NASA OSCAR NRT currents"
            snap.raw_data = {**(snap.raw_data or {}), "oscar": currents}
        except Exception:
            pass
        return snap

    def build_forcing_function(
        self,
        *,
        slick_id: str,
        lat: float,
        lon: float,
        t_start: datetime,
        t_end: datetime,
        step_hours: float = 1.0,
        env_provider: Optional[Any] = None,
        allow_demo_fallback: bool = False,
    ) -> Dict[str, Any]:
        """
        Build a time-interpolated forcing callable f(lon, lat, t_utc) -> (wu, wv, cu, cv).

        If historical forcing is unavailable and allow_demo_fallback=False, returns
        {"available": False, "forcing_fn": None, ...} instead of inventing weather/currents.
        """
        from datetime import timedelta

        samples = []
        cur = t_start if t_start.tzinfo else t_start.replace(tzinfo=timezone.utc)
        end = t_end if t_end.tzinfo else t_end.replace(tzinfo=timezone.utc)
        if end < cur:
            cur, end = end, cur
        provider_names: List[str] = []

        while cur <= end:
            snap = None
            if env_provider is not None:
                try:
                    snap = env_provider.get_conditions(lat, lon, cur)
                    if (snap.raw_data or {}).get("quality") == "OUT_OF_COVERAGE":
                        snap = None
                except Exception:
                    snap = None
            elif settings.OPEN_METEO_ENABLED:
                try:
                    from app.services.environmental.open_meteo_provider import OpenMeteoMarineWindProvider

                    om = OpenMeteoMarineWindProvider()
                    snap = om.get_conditions(lat, lon, cur)
                    snap = self._maybe_apply_oscar(snap, lat, lon, cur)
                except Exception:
                    snap = None

            if snap is None and allow_demo_fallback:
                snap = EnvironmentalSnapshotResponse(
                    id=f"env_demo_{slick_id}_{int(cur.timestamp())}",
                    slick_id=slick_id,
                    timestamp=cur,
                    latitude=lat,
                    longitude=lon,
                    wind=WindData(
                        speed_mps=5.4,
                        direction_deg=240.0,
                        u_component_mps=-4.68,
                        v_component_mps=-2.70,
                        gust_mps=7.2,
                    ),
                    ocean_current=OceanCurrentData(
                        speed_mps=0.38,
                        direction_deg=70.0,
                        u_component_mps=0.357,
                        v_component_mps=0.130,
                        depth_meters=0.5,
                    ),
                    wave=WaveData(significant_wave_height_m=1.2, peak_period_seconds=6.5, mean_direction_deg=235.0),
                    source="DEMO_SYNTHETIC_BASELINE",
                    raw_data={"quality": "DEMO_FALLBACK"},
                    created_at=datetime.now(timezone.utc),
                )

            if snap is None:
                return {
                    "available": False,
                    "forcing_fn": None,
                    "providers_used": provider_names,
                    "reason": "Historical environmental forcing unavailable for requested UTC window.",
                }
            provider_names.append(snap.source)
            if (snap.raw_data or {}).get("quality") == "DEMO_FALLBACK":
                provider_names.append("DEMO_SYNTHETIC_BASELINE")
            samples.append(
                (
                    cur.timestamp(),
                    float(snap.wind.u_component_mps),
                    float(snap.wind.v_component_mps),
                    float(snap.ocean_current.u_component_mps),
                    float(snap.ocean_current.v_component_mps),
                )
            )
            cur += timedelta(hours=max(0.25, step_hours))

        if not samples:
            return {"available": False, "forcing_fn": None, "providers_used": [], "reason": "Empty forcing window."}

        def _forcing_fn(_lon: float, _lat: float, t_utc: datetime):
            ts = (t_utc if t_utc.tzinfo else t_utc.replace(tzinfo=timezone.utc)).timestamp()
            if ts <= samples[0][0]:
                return samples[0][1:]
            if ts >= samples[-1][0]:
                return samples[-1][1:]
            for a, b in zip(samples, samples[1:]):
                if a[0] <= ts <= b[0]:
                    span = max(1e-6, b[0] - a[0])
                    w = (ts - a[0]) / span
                    return (
                        a[1] + w * (b[1] - a[1]),
                        a[2] + w * (b[2] - a[2]),
                        a[3] + w * (b[3] - a[3]),
                        a[4] + w * (b[4] - a[4]),
                    )
            return samples[-1][1:]

        return {
            "available": True,
            "forcing_fn": _forcing_fn,
            "providers_used": sorted(set(provider_names)),
            "sample_count": len(samples),
        }
