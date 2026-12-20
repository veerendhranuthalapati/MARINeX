"""
Spatiotemporal Candidate Generation (Phase 5).

Finds all vessels whose historical tracks intersect the observed spill polygon,
plausible backtracked origin hulls, or the drift corridor within the full
multi-age release hypothesis window—never discarding ships far away at t_acq.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from app.schemas.attribution_contracts import AISObservationContract, SpillEventContract
from app.services.ais.track_reconstruction import ReconstructedTrack, VesselTrackService
from app.utils.geo import geodesic_buffer_bbox, point_in_bbox


def generate_candidate_tracks(
    *,
    event: SpillEventContract,
    observations: List[AISObservationContract],
    mmsi_to_vessel_id: Dict[int, str],
    search_window: Dict[str, Any],
    origin_hulls: List[List[List[float]]],
    track_service: Optional[VesselTrackService] = None,
) -> Dict[str, ReconstructedTrack]:
    """Reconstruct vessel tracks and retain all candidates passing corridor screening."""
    tsvc = track_service or VesselTrackService()
    by_vid: Dict[str, List[AISObservationContract]] = {}
    vid_mmsi: Dict[str, int] = {}

    for obs in observations:
        vid = mmsi_to_vessel_id.get(obs.mmsi, f"vessel_{obs.mmsi}")
        by_vid.setdefault(vid, []).append(obs)
        vid_mmsi[vid] = obs.mmsi

    search_bbox = search_window["search_bbox"]
    t_start: datetime = search_window["t_start_utc"]
    t_end: datetime = search_window["t_end_utc"]

    # Build corridor polygon from observed slick + origin hulls (buffered generously by ~15 km)
    polys: List[Polygon] = []
    if event.geometry.geometry_geojson and event.geometry.geometry_geojson.get("coordinates"):
        coords = event.geometry.geometry_geojson["coordinates"]
        ring = coords[0] if isinstance(coords[0][0], list) else coords
        if len(ring) >= 3:
            polys.append(Polygon(ring))
    for h in origin_hulls:
        if len(h) >= 3:
            polys.append(Polygon(h))

    corridor_poly = unary_union(polys).buffer(0.15) if polys else None  # ~16 km screening buffer

    candidates: Dict[str, ReconstructedTrack] = {}
    for vid, obs_list in by_vid.items():
        track = tsvc.reconstruct(
            vid,
            vid_mmsi[vid],
            obs_list,
            window_start=t_start,
            window_end=t_end,
        )
        all_pts = [pt for seg in track.segments for pt in seg.points]
        if not all_pts:
            continue

        in_time = [pt for pt in all_pts if t_start <= pt.timestamp_utc <= t_end]
        if not in_time:
            continue

        passes_bbox = any(point_in_bbox(pt.longitude, pt.latitude, search_bbox) for pt in in_time)
        passes_corridor = True
        if corridor_poly is not None:
            if len(in_time) >= 2:
                line = LineString([(pt.longitude, pt.latitude) for pt in in_time])
                passes_corridor = corridor_poly.intersects(line)
            else:
                passes_corridor = corridor_poly.contains(Point(in_time[0].longitude, in_time[0].latitude))

        if passes_bbox and passes_corridor:
            candidates[vid] = track

    return candidates
