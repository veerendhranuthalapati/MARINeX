"""
Composite Multi-Provider AIS Orchestrator.

Combines local historical archives (Parquet/DuckDB or CSV) with Global Fishing Watch v3
(identity cross-checks, GAP/LOITERING/ENCOUNTER events, and SAR vessel detections),
without ever inventing missing AIS tracks.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from app.schemas.ais import VesselSchema, VesselTrajectoryResponse
from app.schemas.attribution_contracts import AISObservationContract, VesselIdentityContract
from app.services.ais.gfw_provider import GFWAISProvider
from app.services.ais.identity import resolve_vessel_identities
from app.services.ais.provider import AISProvider


class CompositeAISProvider(AISProvider):
    """Coordinates primary track provider + optional GFW enrichment/events."""

    def __init__(
        self,
        primary_track_provider: Optional[AISProvider] = None,
        gfw_provider: Optional[GFWAISProvider] = None,
    ):
        self.primary = primary_track_provider
        self.gfw = gfw_provider

    def query_vessels(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        vessel_types: Optional[List[str]] = None,
    ) -> List[VesselSchema]:
        merged: Dict[int, VesselSchema] = {}
        if self.primary:
            for v in self.primary.query_vessels(bounding_box, start_time, end_time, vessel_types):
                merged[v.mmsi] = v
        if self.gfw and self.gfw.is_configured:
            for v in self.gfw.query_vessels(bounding_box, start_time, end_time, vessel_types):
                if v.mmsi not in merged:
                    merged[v.mmsi] = v
        return list(merged.values())

    def get_vessel_trajectory(
        self,
        vessel_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Optional[VesselTrajectoryResponse]:
        if self.primary:
            traj = self.primary.get_vessel_trajectory(vessel_id, start_time, end_time)
            if traj:
                return traj
        if self.gfw and self.gfw.is_configured:
            return self.gfw.get_vessel_trajectory(vessel_id, start_time, end_time)
        return None

    def get_all_trajectories_in_window(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
    ) -> List[VesselTrajectoryResponse]:
        if self.primary:
            trajs = self.primary.get_all_trajectories_in_window(bounding_box, start_time, end_time)
            if trajs:
                return trajs
        if self.gfw and self.gfw.is_configured:
            return self.gfw.get_all_trajectories_in_window(bounding_box, start_time, end_time)
        return []

    def collect_window_bundle(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        enrich_with_gfw: bool = True,
    ) -> Dict[str, Any]:
        """Collect raw AIS observations, GFW events, SAR detections, and identity resolutions."""
        observations: List[AISObservationContract] = []
        providers_used: List[str] = []
        incomplete = False

        if self.primary:
            page_size = 50000
            previous_page = None
            while True:
                obs = self.primary.get_positions(bounding_box, start_time, end_time, limit=page_size, offset=len(observations))
                if previous_page is not None and obs == previous_page:
                    incomplete = True
                    break
                observations.extend(obs)
                if len(obs) < page_size:
                    break
                if len(observations) >= 1000000:
                    incomplete = True
                    break
                previous_page = obs
            providers_used.append(self.primary.get_source_information().get("provider_id", "local"))

        gfw_events: List[Dict[str, Any]] = []
        gfw_sar: List[Dict[str, Any]] = []
        gfw_identities: Dict[int, VesselIdentityContract] = {}

        if self.gfw and self.gfw.is_configured:
            providers_used.append("global_fishing_watch_v3")
            if enrich_with_gfw:
                try:
                    gfw_events = self.gfw.get_vessel_events(
                        bounding_box=bounding_box, start_time=start_time, end_time=end_time
                    )
                except Exception:
                    gfw_events = []
                try:
                    gfw_sar = self.gfw.get_sar_vessel_detections(bounding_box, start_time, end_time)
                except Exception:
                    gfw_sar = []
                unique_mmsis = sorted({o.mmsi for o in observations})
                for mmsi in unique_mmsis[:25]:
                    try:
                        ident = self.gfw.get_vessel_static_data(str(mmsi))
                        if ident:
                            gfw_identities[mmsi] = ident
                    except Exception:
                        pass

        identities, mmsi_map = resolve_vessel_identities(observations, gfw_identities)

        if incomplete:
            coverage_status = "AIS_TRACKS_INCOMPLETE"
        elif observations:
            coverage_status = "TRACKS_AVAILABLE"
        elif self.gfw and self.gfw.is_configured and (gfw_events or gfw_sar):
            coverage_status = "AIS_TRACKS_RESTRICTED_GFW_EVENTS_ONLY"
        elif not self.primary and not (self.gfw and self.gfw.is_configured):
            coverage_status = "NO_AIS_PROVIDER_CONFIGURED"
        else:
            coverage_status = "NO_AIS_OBSERVATION_IN_WINDOW"

        return {
            "observations": observations,
            "identities": identities,
            "mmsi_to_vessel_id": mmsi_map,
            "gfw_events": gfw_events,
            "gfw_sar_detections": gfw_sar,
            "providers_used": providers_used,
            "coverage_status": coverage_status,
            "observations_complete": not incomplete,
            "observation_count": len(observations),
        }

    def get_coverage_metadata(
        self, bounding_box: List[float], start_time: datetime, end_time: datetime
    ) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"providers": []}
        if self.primary:
            meta["providers"].append(self.primary.get_coverage_metadata(bounding_box, start_time, end_time))
        if self.gfw:
            meta["providers"].append(self.gfw.get_coverage_metadata(bounding_box, start_time, end_time))
        return meta

    def get_source_information(self) -> Dict[str, Any]:
        return {
            "provider_id": "composite_ais_provider",
            "primary": self.primary.get_source_information() if self.primary else None,
            "gfw": self.gfw.get_source_information() if self.gfw else None,
        }
