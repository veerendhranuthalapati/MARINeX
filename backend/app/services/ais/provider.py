from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Dict, Any, Optional
from app.schemas.ais import VesselSchema, AISPointSchema, VesselTrajectoryResponse
from app.schemas.attribution_contracts import AISObservationContract, VesselIdentityContract


class AISProvider(ABC):
    """
    Abstract Interface for AIS (Automatic Identification System) Data Providers.
    Allows transparent switching between historical CSV/Parquet replays,
    Global Fishing Watch API v3, mock test fixtures, and live streaming providers.
    """

    @abstractmethod
    def query_vessels(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        vessel_types: Optional[List[str]] = None
    ) -> List[VesselSchema]:
        """Query unique vessels active within the spatial bounding box and time window."""
        pass

    @abstractmethod
    def get_vessel_trajectory(
        self,
        vessel_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Optional[VesselTrajectoryResponse]:
        """Retrieve chronological AIS breadcrumb trajectory for a specific vessel."""
        pass

    @abstractmethod
    def get_all_trajectories_in_window(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime
    ) -> List[VesselTrajectoryResponse]:
        """Retrieve all vessel trajectories within spatial and temporal bounds."""
        pass

    # --- Extended provider-independent attribution interfaces (v2) ---

    def get_positions(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        limit: int = 1000,
        offset: int = 0,
    ) -> List[AISObservationContract]:
        """Paginated raw AIS observations preserving provider metadata."""
        trajs = self.get_all_trajectories_in_window(bounding_box, start_time, end_time)
        obs: List[AISObservationContract] = []
        src = self.get_source_information().get("provider_id", "unknown")
        for t in trajs:
            for pt in t.points:
                obs.append(
                    AISObservationContract(
                        mmsi=t.vessel.mmsi,
                        imo=t.vessel.imo,
                        vessel_name=t.vessel.vessel_name,
                        latitude=pt.latitude,
                        longitude=pt.longitude,
                        timestamp_utc=pt.timestamp,
                        sog_knots=pt.speed,
                        cog_degrees=pt.course,
                        true_heading_degrees=pt.heading,
                        nav_status=pt.navigation_status,
                        source_provider=src,
                        original_record_id=pt.id,
                    )
                )
        return obs[offset : offset + limit]

    def get_historical_track(
        self,
        mmsi_or_vessel_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Optional[VesselTrajectoryResponse]:
        """Alias to retrieve a single vessel's historical track."""
        return self.get_vessel_trajectory(mmsi_or_vessel_id, start_time, end_time)

    def get_vessel_static_data(self, identifier: str) -> Optional[VesselIdentityContract]:
        """Retrieve vessel static identity metadata by MMSI, IMO, or vessel_id."""
        traj = self.get_vessel_trajectory(identifier)
        if not traj:
            return None
        v = traj.vessel
        return VesselIdentityContract(
            vessel_id=v.id,
            mmsi=v.mmsi,
            imo=v.imo,
            vessel_name=v.vessel_name,
            vessel_type=v.vessel_type,
            flag=v.flag,
            data_source=self.get_source_information().get("provider_id", "unknown"),
        )

    def get_coverage_metadata(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
    ) -> Dict[str, Any]:
        """Report spatial/temporal provider coverage and limitations."""
        return {
            "provider_id": self.get_source_information().get("provider_id", "unknown"),
            "tracks_available": True,
            "coverage_status": "LOCAL_ARCHIVE",
            "bounding_box": bounding_box,
            "start_time_utc": start_time.isoformat(),
            "end_time_utc": end_time.isoformat(),
        }

    def get_source_information(self) -> Dict[str, Any]:
        """Describe provider provenance, licensing, and capabilities."""
        return {
            "provider_id": self.__class__.__name__,
            "provider_type": "AIS",
            "tracks_supported": True,
            "events_supported": False,
        }
