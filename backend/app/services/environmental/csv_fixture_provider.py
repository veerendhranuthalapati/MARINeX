"""
Local CSV environmental forcing for tests and synthetic SIH26143 scenarios.

Columns (header, case-insensitive):
  timestamp_utc, latitude, longitude, current_u_ms, current_v_ms,
  wind_u_ms, wind_v_ms [, wave_drift_u_ms, wave_drift_v_ms]
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
import math

from app.schemas.environment import EnvironmentalSnapshotResponse, OceanCurrentData, WindData
from app.services.environmental.provider import EnvironmentalProvider


class CSVEnvironmentalProvider(EnvironmentalProvider):
    def __init__(self, csv_path: Path, source_name: str = "local_csv_fixture"):
        self.csv_path = Path(csv_path)
        self.source_name = source_name
        self._rows: List[dict] = []
        self._load()

    def provider_id(self) -> str:
        return f"csv_env_{self.csv_path.stem}"

    def metadata(self) -> dict:
        return {
            "source": self.source_name,
            "path": str(self.csv_path),
            "row_count": len(self._rows),
            "units": {"current": "m/s east/north", "wind": "m/s east/north"},
        }

    def _load(self) -> None:
        if not self.csv_path.is_file():
            return
        with open(self.csv_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                norm = {k.strip().lower(): v for k, v in row.items()}
                self._rows.append(norm)

    @staticmethod
    def _parse_ts(raw: str) -> datetime:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)

    def _nearest(self, lat: float, lon: float, timestamp: datetime) -> Optional[dict]:
        if not self._rows:
            return None
        t = timestamp.astimezone(timezone.utc)
        best = None
        best_score = float("inf")
        for row in self._rows:
            try:
                rlat = float(row["latitude"])
                rlon = float(row["longitude"])
                rts = self._parse_ts(row["timestamp_utc"])
            except (KeyError, ValueError):
                continue
            dt = abs((rts - t).total_seconds())
            dloc = (rlat - lat) ** 2 + (rlon - lon) ** 2
            score = dt + dloc * 1e6
            if score < best_score:
                best_score = score
                best = row
        return best

    def get_conditions(
        self,
        lat: float,
        lon: float,
        timestamp: datetime,
        bbox: Optional[List[float]] = None,
    ) -> EnvironmentalSnapshotResponse:
        row = self._nearest(lat, lon, timestamp)
        if row is None:
            return EnvironmentalSnapshotResponse(
                id=f"env_csv_missing_{int(timestamp.timestamp())}",
                latitude=lat,
                longitude=lon,
                timestamp=timestamp.astimezone(timezone.utc),
                wind=WindData(speed_mps=0.0, direction_deg=0.0, u_component_mps=0.0, v_component_mps=0.0),
                ocean_current=OceanCurrentData(
                    speed_mps=0.0, direction_deg=0.0, u_component_mps=0.0, v_component_mps=0.0
                ),
                source=self.source_name,
                raw_data={"quality": "OUT_OF_COVERAGE", "status_label": "SYNTHETIC_FIXTURE"},
                created_at=datetime.now(timezone.utc),
            )
        cu = float(row["current_u_ms"])
        cv = float(row["current_v_ms"])
        wu = float(row.get("wind_u_ms", 0) or 0)
        wv = float(row.get("wind_v_ms", 0) or 0)
        ws = math.hypot(wu, wv)
        cs = math.hypot(cu, cv)
        return EnvironmentalSnapshotResponse(
            id=f"env_csv_{int(timestamp.timestamp())}",
            latitude=lat,
            longitude=lon,
            timestamp=timestamp.astimezone(timezone.utc),
            wind=WindData(
                speed_mps=ws,
                direction_deg=0.0,
                u_component_mps=wu,
                v_component_mps=wv,
            ),
            ocean_current=OceanCurrentData(
                speed_mps=cs,
                direction_deg=0.0,
                u_component_mps=cu,
                v_component_mps=cv,
            ),
            source=self.source_name,
            raw_data={"quality": "AVAILABLE", "status_label": "SYNTHETIC_FIXTURE"},
            created_at=datetime.now(timezone.utc),
        )