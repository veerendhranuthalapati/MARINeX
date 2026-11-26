"""OSCAR currents via NASA Harmony (optional, Earthdata-authenticated)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.core.config import settings
from app.schemas.environment import EnvironmentalSnapshotResponse, OceanCurrentData, WaveData, WindData
from app.services.environmental.provider import EnvironmentalProvider
from app.services.external_data.earthdata_auth import auth_configured
from app.services.external_data.oscar_service import fetch_point_currents


class OscarEnvironmentalProvider(EnvironmentalProvider):
    @property
    def available(self) -> bool:
        return bool(settings.NASA_OSCAR_ENABLED and auth_configured())

    def provider_id(self) -> str:
        return "nasa_podaac_oscar_nrt"

    def metadata(self) -> Dict[str, str]:
        return {
            "dataset": settings.NASA_OSCAR_SHORT_NAME,
            "collection_id": settings.NASA_OSCAR_COLLECTION_ID,
            "quality_level": "NRT",
            "spatial_resolution_deg": "0.25",
            "doi": "10.5067/OSCAR-25N20",
            "caution": "Daily averaged 0.25° grid; not for high-precision coastal hindcast.",
        }

    def get_conditions(
        self,
        lat: float,
        lon: float,
        timestamp: datetime,
        bbox: Optional[List[float]] = None,
    ) -> EnvironmentalSnapshotResponse:
        if not self.available:
            raise RuntimeError("OSCAR provider not available")

        currents = fetch_point_currents(lat, lon, timestamp)
        # Wind forcing is unchanged — OSCAR is not a wind product
        return EnvironmentalSnapshotResponse(
            id=f"env_oscar_{timestamp.strftime('%Y%m%d%H')}",
            slick_id=None,
            timestamp=timestamp,
            latitude=lat,
            longitude=lon,
            wind=WindData(
                speed_mps=0.0,
                direction_deg=0.0,
                u_component_mps=0.0,
                v_component_mps=0.0,
            ),
            ocean_current=OceanCurrentData(
                speed_mps=currents["speed_mps"],
                direction_deg=currents["direction_deg"],
                u_component_mps=currents["u_component_mps"],
                v_component_mps=currents["v_component_mps"],
                depth_meters=0.0,
            ),
            wave=None,
            source=f"NASA PO.DAAC {settings.NASA_OSCAR_SHORT_NAME} (NRT)",
            raw_data={
                **currents,
                "wind_source": "NOT_PROVIDED_BY_OSCAR",
            },
            created_at=datetime.now(timezone.utc),
        )
