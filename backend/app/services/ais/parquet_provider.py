"""
DuckDB + Partitioned Parquet AIS Provider (local historical archives).

Supports large-scale MarineCadastre / NOAA OCM / local Parquet partitions
via predicate pushdown without loading entire archives into memory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import logger
from app.schemas.ais import AISPointSchema, VesselSchema, VesselTrajectoryResponse
from app.schemas.attribution_contracts import AISObservationContract
from app.services.ais.provider import AISProvider


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _text(value: Any, default: str) -> str:
    """Treat null and the string 'nan' as missing. Pandas reads null strings as NaN."""
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return default
    return text


class ParquetAISProvider(AISProvider):
    """Historical AIS provider backed by partitioned Parquet + DuckDB."""

    def __init__(self, parquet_dir: Path, source_name: str = "local_parquet_ais"):
        self.parquet_dir = Path(parquet_dir)
        self.source_name = source_name
        self._available = self.parquet_dir.exists() and any(self.parquet_dir.rglob("*.parquet"))

    @property
    def is_available(self) -> bool:
        return self._available

    def _connect(self):
        import duckdb

        con = duckdb.connect(":memory:")
        con.execute("SET threads TO 4")
        glob_expr = (self.parquet_dir / "**" / "*.parquet").as_posix()
        con.execute(f"CREATE OR REPLACE VIEW ais AS SELECT * FROM read_parquet('{glob_expr}')")
        return con

    def query_vessels(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        vessel_types: Optional[List[str]] = None,
    ) -> List[VesselSchema]:
        if not self._available:
            return []
        min_lon, min_lat, max_lon, max_lat = bounding_box
        t0, t1 = _utc(start_time).isoformat(), _utc(end_time).isoformat()
        con = self._connect()
        try:
            df = con.execute(
                """
                SELECT mmsi,
                       arg_max(imo, timestamp) AS imo,
                       arg_max(vessel_name, timestamp) AS vessel_name,
                       arg_max(vessel_type, timestamp) AS vessel_type,
                       arg_max(flag, timestamp) AS flag,
                       count(*) AS point_count,
                       avg(speed_knots) AS avg_speed
                FROM ais
                WHERE longitude BETWEEN ? AND ?
                  AND latitude BETWEEN ? AND ?
                  AND timestamp >= ? AND timestamp <= ?
                GROUP BY mmsi
                """,
                [min_lon, max_lon, min_lat, max_lat, t0, t1],
            ).df()
        finally:
            con.close()

        vessels: List[VesselSchema] = []
        for _, row in df.iterrows():
            vtype = _text(row.get("vessel_type"), "Unknown")
            if vessel_types and vtype not in vessel_types:
                continue
            mmsi = int(row["mmsi"])
            vessels.append(
                VesselSchema(
                    id=f"vessel_{mmsi}",
                    mmsi=mmsi,
                    imo=int(row["imo"]) if pd.notna(row.get("imo")) else None,
                    vessel_name=_text(row.get("vessel_name"), f"MMSI {mmsi}"),
                    vessel_type=vtype,
                    flag=_text(row.get("flag"), "Unknown"),
                    metadata_json={
                        "point_count": int(row["point_count"]),
                        "avg_speed_knots": round(float(row["avg_speed"] or 0.0), 2),
                        "source_provider": self.source_name,
                    },
                )
            )
        return vessels

    def get_vessel_trajectory(
        self,
        vessel_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Optional[VesselTrajectoryResponse]:
        if not self._available:
            return None
        try:
            mmsi = int(str(vessel_id).replace("vessel_", ""))
        except ValueError:
            return None

        clauses = ["mmsi = ?"]
        params: List[Any] = [mmsi]
        if start_time:
            clauses.append("timestamp >= ?")
            params.append(_utc(start_time).isoformat())
        if end_time:
            clauses.append("timestamp <= ?")
            params.append(_utc(end_time).isoformat())

        con = self._connect()
        try:
            df = con.execute(
                f"SELECT * FROM ais WHERE {' AND '.join(clauses)} ORDER BY timestamp",
                params,
            ).df()
        finally:
            con.close()

        if df.empty:
            return None

        row0 = df.iloc[0]
        vessel = VesselSchema(
            id=f"vessel_{mmsi}",
            mmsi=mmsi,
            imo=int(row0["imo"]) if pd.notna(row0.get("imo")) else None,
            vessel_name=_text(row0.get("vessel_name"), f"MMSI {mmsi}"),
            vessel_type=_text(row0.get("vessel_type"), "Unknown"),
            flag=_text(row0.get("flag"), "Unknown"),
        )
        points: List[AISPointSchema] = []
        for _, pt in df.iterrows():
            ts = pd.to_datetime(pt["timestamp"], utc=True).to_pydatetime()
            points.append(
                AISPointSchema(
                    id=f"pt_{mmsi}_{int(ts.timestamp())}",
                    vessel_id=vessel.id,
                    timestamp=ts,
                    latitude=float(pt["latitude"]),
                    longitude=float(pt["longitude"]),
                    speed=float(pt.get("speed_knots") or 0.0),
                    course=float(pt.get("course_deg") or 0.0),
                    heading=float(pt.get("heading_deg") or 0.0),
                    navigation_status=str(pt.get("nav_status") or "Unknown"),
                )
            )
        return VesselTrajectoryResponse(
            vessel=vessel,
            points=points,
            point_count=len(points),
            start_time=points[0].timestamp,
            end_time=points[-1].timestamp,
        )

    def get_all_trajectories_in_window(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
    ) -> List[VesselTrajectoryResponse]:
        vessels = self.query_vessels(bounding_box, start_time, end_time)
        out: List[VesselTrajectoryResponse] = []
        for v in vessels:
            t = self.get_vessel_trajectory(v.id, start_time, end_time)
            if t and t.point_count > 0:
                out.append(t)
        return out

    def get_positions(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        limit: int = 1000,
        offset: int = 0,
    ) -> List[AISObservationContract]:
        if not self._available:
            return []
        min_lon, min_lat, max_lon, max_lat = bounding_box
        t0, t1 = _utc(start_time).isoformat(), _utc(end_time).isoformat()
        con = self._connect()
        try:
            df = con.execute(
                """
                SELECT * FROM ais
                WHERE longitude BETWEEN ? AND ?
                  AND latitude BETWEEN ? AND ?
                  AND timestamp >= ? AND timestamp <= ?
                ORDER BY ALL
                LIMIT ? OFFSET ?
                """,
                [min_lon, max_lon, min_lat, max_lat, t0, t1, int(limit), int(offset)],
            ).df()
        finally:
            con.close()

        obs: List[AISObservationContract] = []
        for idx, pt in df.iterrows():
            ts = pd.to_datetime(pt["timestamp"], utc=True).to_pydatetime()
            obs.append(
                AISObservationContract(
                    mmsi=int(pt["mmsi"]),
                    imo=int(pt["imo"]) if pd.notna(pt.get("imo")) else None,
                    vessel_name=_text(pt.get("vessel_name"), ""),
                    latitude=float(pt["latitude"]),
                    longitude=float(pt["longitude"]),
                    timestamp_utc=ts,
                    sog_knots=float(pt["speed_knots"]) if pd.notna(pt.get("speed_knots")) else None,
                    cog_degrees=float(pt["course_deg"]) if pd.notna(pt.get("course_deg")) else None,
                    true_heading_degrees=float(pt["heading_deg"]) if pd.notna(pt.get("heading_deg")) else None,
                    nav_status=str(pt.get("nav_status") or ""),
                    source_provider=self.source_name,
                    original_record_id=f"pq_{pt['mmsi']}_{int(ts.timestamp())}_{idx}",
                )
            )
        return obs

    def get_coverage_metadata(
        self, bounding_box: List[float], start_time: datetime, end_time: datetime
    ) -> Dict[str, Any]:
        return {
            "provider_id": self.source_name,
            "tracks_available": self._available,
            "coverage_status": "LOCAL_PARQUET_AVAILABLE" if self._available else "NO_LOCAL_PARQUET_FILES",
            "parquet_dir": str(self.parquet_dir),
            "bounding_box": bounding_box,
            "start_time_utc": _utc(start_time).isoformat(),
            "end_time_utc": _utc(end_time).isoformat(),
        }

    def get_source_information(self) -> Dict[str, Any]:
        return {
            "provider_id": self.source_name,
            "provider_type": "LOCAL_PARQUET_DUCKDB",
            "tracks_supported": self._available,
            "events_supported": False,
        }
