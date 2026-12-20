"""
Vessel-to-Spill Trajectory Matching Service (Phase 5).

Evaluates spatial, temporal, drift, AIS-quality, movement, SAR-match, and
identity reliability features across ALL plausible spill-age hypotheses.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from shapely.geometry import LineString, Point, Polygon

from app.schemas.attribution_contracts import (
    SpillEventContract,
    VesselIdentityContract,
)
from app.services.ais.track_reconstruction import ReconstructedTrack
from app.services.drift.service import LagrangianEnsembleDriftEngine
from app.utils.geo import haversine_km, point_to_polygon_distance_km, trajectory_intersects_polygon


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class VesselMatchingService:
    """Computes raw physical compatibility metrics between a reconstructed track and spill hypotheses."""

    def __init__(self, drift_engine: Optional[LagrangianEnsembleDriftEngine] = None):
        self.drift_engine = drift_engine or LagrangianEnsembleDriftEngine()

    def match_candidate(
        self,
        *,
        event: SpillEventContract,
        track: ReconstructedTrack,
        identity: Optional[VesselIdentityContract],
        drift_hypotheses: List[Dict[str, Any]],
        forcing_fn: Optional[Any],
        gfw_events: List[Dict[str, Any]],
        sar_match: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        all_pts = [pt for seg in track.segments for pt in seg.points]
        obs_pts = [pt for pt in all_pts if not pt.is_interpolated]
        acq_time = _utc(event.acquisition.acquisition_center_utc or event.detection_timestamp_utc)

        # Fallback origin = observed slick centroid/polygon when drift unavailable
        obs_coords = []
        if event.geometry.geometry_geojson and event.geometry.geometry_geojson.get("coordinates"):
            c = event.geometry.geometry_geojson["coordinates"]
            obs_coords = c[0] if isinstance(c[0][0], list) else c

        hyp_evals: List[Dict[str, Any]] = []
        if drift_hypotheses:
            for hyp in drift_hypotheses:
                h_coords = hyp["origin_hull_95"]["coordinates"][0]
                h_cent = hyp["probable_centroid"]
                h_time = _utc(hyp["end_time_utc"])
                half_win_min = max(45.0, hyp["duration_hours"] * 0.4 * 60.0)
                hyp_evals.append(
                    self._eval_against_region(
                        all_pts=all_pts,
                        obs_pts=obs_pts,
                        region_coords=h_coords,
                        region_centroid=h_cent,
                        target_time=h_time,
                        window_half_minutes=half_win_min,
                        duration_hours=hyp["duration_hours"],
                    )
                )
        elif obs_coords and event.geometry.centroid:
            hyp_evals.append(
                self._eval_against_region(
                    all_pts=all_pts,
                    obs_pts=obs_pts,
                    region_coords=obs_coords,
                    region_centroid=event.geometry.centroid,
                    target_time=acq_time,
                    window_half_minutes=120.0,
                    duration_hours=0.0,
                )
            )

        # Select best compatible hypothesis (maximizing combined spatial*temporal match)
        best_h = max(
            hyp_evals,
            key=lambda h: h["spatial_score"] * 0.55 + h["temporal_score"] * 0.45,
        )

        # Optional forward drift check from candidate CPA to t_acq
        forward_drift_res: Optional[Dict[str, Any]] = None
        if drift_hypotheses and forcing_fn is not None and obs_coords and best_h["cpa_point"] is not None:
            cpa_pt = best_h["cpa_point"]
            if cpa_pt.timestamp_utc < acq_time - timedelta(minutes=15):
                forward_drift_res = self.drift_engine.forward_footprint_overlap(
                    release_point=[cpa_pt.longitude, cpa_pt.latitude],
                    release_time_utc=cpa_pt.timestamp_utc,
                    acquisition_time_utc=acq_time,
                    observed_polygon_coords=obs_coords,
                    forcing_fn=forcing_fn,
                )

        # Stability across multiple drift hypotheses
        compatible_hyp_count = sum(
            1 for h in hyp_evals if h["spatial_score"] >= 50.0 and h["temporal_score"] >= 50.0
        )

        # GFW events linked to this MMSI
        vessel_gfw_events = [
            ev for ev in gfw_events
            if str((ev.get("vessel") or {}).get("ssvid") or "") == str(track.mmsi)
        ]

        return {
            "best_hypothesis": best_h,
            "all_hypotheses": hyp_evals,
            "compatible_hypothesis_count": compatible_hyp_count,
            "forward_drift": forward_drift_res,
            "gfw_events": vessel_gfw_events,
            "sar_match": sar_match,
            "identity": identity,
            "coverage_metrics": track.coverage_metrics,
            "movement": track.movement,
            "drift_available": bool(drift_hypotheses),
        }

    @staticmethod
    def _eval_against_region(
        *,
        all_pts: List[Any],
        obs_pts: List[Any],
        region_coords: List[List[float]],
        region_centroid: List[float],
        target_time: datetime,
        window_half_minutes: float,
        duration_hours: float,
    ) -> Dict[str, Any]:
        t_min = target_time - timedelta(minutes=window_half_minutes)
        t_max = target_time + timedelta(minutes=window_half_minutes)

        pts_in_win = [p for p in all_pts if t_min <= p.timestamp_utc <= t_max]
        obs_in_win = [p for p in obs_pts if t_min <= p.timestamp_utc <= t_max]
        eval_pts = pts_in_win if pts_in_win else all_pts

        # Time-synchronized distance & CPA
        best_pt = None
        min_poly_dist_km = float("inf")
        min_cent_dist_km = float("inf")
        for p in eval_pts:
            d_poly = point_to_polygon_distance_km(p.latitude, p.longitude, region_coords)
            d_cent = haversine_km(p.latitude, p.longitude, region_centroid[1], region_centroid[0])
            if d_poly < min_poly_dist_km or (d_poly == min_poly_dist_km and d_cent < min_cent_dist_km):
                min_poly_dist_km = d_poly
                min_cent_dist_km = d_cent
                best_pt = p

        line_coords = [(p.longitude, p.latitude) for p in eval_pts]
        intersects = trajectory_intersects_polygon(line_coords, region_coords) if len(eval_pts) >= 1 else False

        # Dwell inside origin polygon during hypothesis window
        poly = Polygon(region_coords)
        dwell_min = 0.0
        inside_win_pts = [p for p in pts_in_win if poly.contains(Point(p.longitude, p.latitude))]
        if len(inside_win_pts) >= 2:
            dwell_min = (inside_win_pts[-1].timestamp_utc - inside_win_pts[0].timestamp_utc).total_seconds() / 60.0
        elif len(inside_win_pts) == 1:
            dwell_min = 5.0

        time_delta_min = (
            abs((best_pt.timestamp_utc - target_time).total_seconds()) / 60.0 if best_pt else 9999.0
        )

        # Transparent normalized spatial & temporal component sub-scores
        if intersects or min_poly_dist_km == 0.0:
            spatial_score = 95.0 if not (best_pt and best_pt.is_interpolated) else 80.0
        else:
            spatial_score = 90.0 * math.exp(-min_poly_dist_km / 6.0)

        sigma_t = max(60.0, window_half_minutes)
        temporal_score = 100.0 * math.exp(-((time_delta_min / sigma_t) ** 2))
        if not pts_in_win:
            temporal_score *= 0.35  # strong penalty when track does not cover hypothesis window
        elif not obs_in_win:
            temporal_score *= 0.80  # interpolated-only coverage penalty

        return {
            "duration_hours": duration_hours,
            "target_time_utc": target_time,
            "cpa_point": best_pt,
            "cpa_is_interpolated": bool(best_pt.is_interpolated) if best_pt else False,
            "min_poly_dist_km": round(min_poly_dist_km, 3),
            "min_cent_dist_km": round(min_cent_dist_km, 3),
            "intersects_origin": intersects,
            "dwell_minutes": round(dwell_min, 1),
            "time_delta_minutes": round(time_delta_min, 1),
            "has_window_coverage": bool(pts_in_win),
            "has_observed_window_coverage": bool(obs_in_win),
            "spatial_score": round(max(0.0, min(100.0, spatial_score)), 2),
            "temporal_score": round(max(0.0, min(100.0, temporal_score)), 2),
        }
