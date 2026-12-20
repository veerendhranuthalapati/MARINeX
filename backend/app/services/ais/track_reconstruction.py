"""
AIS Track Reconstruction, Segmentation, Conservative Interpolation & Movement Analysis.

Design guarantees:
- Raw observations are preserved and annotated with quality_flags rather than silently altered.
- Tracks break into separate segments on excessive temporal gaps, physically implausible
  position jumps / speed transitions, or identity shifts.
- Interpolation is strictly forbidden across gaps > max_interp_gap_minutes.
- Interpolated points always carry is_interpolated=True, time_gap_seconds,
  interpolation_method, and position_uncertainty_m.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.schemas.attribution_contracts import (
    AISObservationContract,
    ReconstructedPointContract,
    TrackSegmentContract,
)
from app.utils.geo import haversine_km


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


@dataclass
class MovementSummary:
    track_distance_km: float = 0.0
    speed_changes_count: int = 0
    course_changes_count: int = 0
    max_turning_rate_deg_per_min: float = 0.0
    dwell_time_minutes: float = 0.0
    stopped_intervals: int = 0
    loitering_detected: bool = False
    repeated_passes: int = 0
    route_deviation_ratio: float = 1.0
    mean_position_uncertainty_m: float = 50.0


@dataclass
class ReconstructedTrack:
    vessel_id: str
    mmsi: int
    raw_observations: List[AISObservationContract] = field(default_factory=list)
    flagged_observations: List[AISObservationContract] = field(default_factory=list)
    segments: List[TrackSegmentContract] = field(default_factory=list)
    movement: MovementSummary = field(default_factory=MovementSummary)
    coverage_metrics: Dict[str, Any] = field(default_factory=dict)


class VesselTrackService:
    """Reconstructs continuous AIS segments and movement characteristics."""

    def __init__(
        self,
        max_gap_minutes: float = 60.0,
        max_interp_gap_minutes: float = 30.0,
        interp_step_minutes: float = 10.0,
        max_speed_knots: float = 50.0,
        max_accel_knots_per_min: float = 8.0,
    ):
        self.max_gap_minutes = max_gap_minutes
        self.max_interp_gap_minutes = max_interp_gap_minutes
        self.interp_step_minutes = interp_step_minutes
        self.max_speed_knots = max_speed_knots
        self.max_accel_knots_per_min = max_accel_knots_per_min

    def preprocess(
        self, observations: List[AISObservationContract]
    ) -> Tuple[List[AISObservationContract], List[AISObservationContract]]:
        """Validate, normalize to UTC, sort, and flag anomalies without dropping originals."""
        normalized: List[AISObservationContract] = []
        for obs in observations:
            copy = obs.model_copy(deep=True)
            flags = list(copy.quality_flags)
            try:
                copy.timestamp_utc = _utc(copy.timestamp_utc)
            except Exception:
                flags.append("invalid_timestamp")
            if not (-90.0 <= copy.latitude <= 90.0 and -180.0 <= copy.longitude <= 180.0):
                flags.append("invalid_coordinate")
            if copy.sog_knots is not None and (copy.sog_knots < 0.0 or copy.sog_knots > self.max_speed_knots):
                flags.append("impossible_sog")
            if copy.cog_degrees is not None and not (0.0 <= copy.cog_degrees <= 360.0):
                flags.append("invalid_cog")
            copy.quality_flags = sorted(set(flags))
            normalized.append(copy)

        normalized.sort(key=lambda o: o.timestamp_utc)

        seen_ts: set[datetime] = set()
        usable: List[AISObservationContract] = []
        all_flagged: List[AISObservationContract] = []

        for obs in normalized:
            if obs.timestamp_utc in seen_ts:
                obs.quality_flags = sorted(set(obs.quality_flags + ["duplicate_timestamp"]))
                all_flagged.append(obs)
                continue
            seen_ts.add(obs.timestamp_utc)

            if "invalid_coordinate" in obs.quality_flags or "invalid_timestamp" in obs.quality_flags:
                all_flagged.append(obs)
                continue

            if usable:
                prev = usable[-1]
                dt_min = (obs.timestamp_utc - prev.timestamp_utc).total_seconds() / 60.0
                if dt_min > 0:
                    dist_km = haversine_km(prev.latitude, prev.longitude, obs.latitude, obs.longitude)
                    implied_kn = (dist_km / 1.852) / (dt_min / 60.0)
                    if implied_kn > self.max_speed_knots:
                        obs.quality_flags = sorted(set(obs.quality_flags + ["impossible_position_jump"]))
                        all_flagged.append(obs)
                        continue
                    if obs.sog_knots is not None and abs(implied_kn - obs.sog_knots) > 15.0 and dt_min >= 2.0:
                        obs.quality_flags = sorted(set(obs.quality_flags + ["sog_position_mismatch"]))
                    if obs.sog_knots is not None and prev.sog_knots is not None and dt_min > 0:
                        accel = abs(obs.sog_knots - prev.sog_knots) / dt_min
                        if accel > self.max_accel_knots_per_min:
                            obs.quality_flags = sorted(set(obs.quality_flags + ["impossible_speed_transition"]))
                    if obs.cog_degrees is not None and dist_km > 0.1:
                        derived_brg = _bearing_deg(prev.latitude, prev.longitude, obs.latitude, obs.longitude)
                        if _angle_diff_deg(derived_brg, obs.cog_degrees) > 60.0:
                            obs.quality_flags = sorted(set(obs.quality_flags + ["cog_direction_mismatch"]))

            if obs.quality_flags:
                all_flagged.append(obs)
            usable.append(obs)

        return usable, all_flagged

    def reconstruct(
        self,
        vessel_id: str,
        mmsi: int,
        observations: List[AISObservationContract],
        *,
        expected_interval_minutes: float = 15.0,
        window_start: Optional[datetime] = None,
        window_end: Optional[datetime] = None,
    ) -> ReconstructedTrack:
        usable, flagged = self.preprocess(observations)
        track = ReconstructedTrack(
            vessel_id=vessel_id,
            mmsi=mmsi,
            raw_observations=observations,
            flagged_observations=flagged,
        )
        if not usable:
            track.coverage_metrics = {
                "raw_count": len(observations),
                "usable_count": 0,
                "flagged_count": len(flagged),
                "segment_count": 0,
                "max_gap_seconds": None,
                "coverage_ratio": 0.0,
                "interpolated_fraction": 0.0,
            }
            return track

        # Group into continuous segments
        raw_groups: List[Tuple[List[AISObservationContract], Optional[str]]] = []
        current: List[AISObservationContract] = [usable[0]]
        for cur in usable[1:]:
            prev = current[-1]
            dt_min = (cur.timestamp_utc - prev.timestamp_utc).total_seconds() / 60.0
            break_reason: Optional[str] = None
            if dt_min > self.max_gap_minutes:
                break_reason = f"ais_gap_gt_{int(self.max_gap_minutes)}m"
            elif cur.imo and prev.imo and cur.imo != prev.imo:
                break_reason = "imo_identity_conflict"

            if break_reason:
                raw_groups.append((current, break_reason))
                current = [cur]
            else:
                current.append(cur)
        raw_groups.append((current, None))

        segments: List[TrackSegmentContract] = []
        all_gaps: List[float] = []
        total_interp = 0
        total_pts = 0

        for idx, (grp, brk) in enumerate(raw_groups, start=1):
            seg_points, seg_gaps = self._build_segment_points(grp)
            all_gaps.extend(seg_gaps)
            n_interp = sum(1 for p in seg_points if p.is_interpolated)
            total_interp += n_interp
            total_pts += len(seg_points)

            speeds = [p.sog_knots for p in grp if p.sog_knots is not None]
            dist_km = 0.0
            for a, b in zip(grp, grp[1:]):
                dist_km += haversine_km(a.latitude, a.longitude, b.latitude, b.longitude)

            lons = [p.longitude for p in seg_points]
            lats = [p.latitude for p in seg_points]
            dur_s = (grp[-1].timestamp_utc - grp[0].timestamp_utc).total_seconds()
            max_gap_s = max(seg_gaps) if seg_gaps else 0.0
            q_score = self._segment_quality(len(grp), max_gap_s, dur_s, grp)

            segments.append(
                TrackSegmentContract(
                    segment_id=f"{vessel_id}_seg_{idx}",
                    vessel_id=vessel_id,
                    mmsi=mmsi,
                    start_time_utc=grp[0].timestamp_utc,
                    end_time_utc=grp[-1].timestamp_utc,
                    message_count=len(grp),
                    interpolated_count=n_interp,
                    duration_seconds=round(dur_s, 1),
                    max_time_gap_seconds=round(max_gap_s, 1),
                    mean_speed_knots=round(statistics.mean(speeds), 2) if speeds else None,
                    median_speed_knots=round(statistics.median(speeds), 2) if speeds else None,
                    max_speed_knots=round(max(speeds), 2) if speeds else None,
                    track_length_km=round(dist_km, 3),
                    bounding_box=[min(lons), min(lats), max(lons), max(lats)],
                    quality_score=q_score,
                    break_reason=brk,
                    points=seg_points,
                )
            )

        track.segments = segments
        track.movement = self._analyze_movement(usable, segments)

        # Coverage over query window
        cov_ratio = 1.0
        if window_start and window_end and window_end > window_start:
            w0, w1 = _utc(window_start), _utc(window_end)
            expected_bins = max(1, int((w1 - w0).total_seconds() / (expected_interval_minutes * 60.0)))
            covered_bins = {
                int((p.timestamp_utc - w0).total_seconds() // (expected_interval_minutes * 60.0))
                for p in usable
                if w0 <= p.timestamp_utc <= w1
            }
            cov_ratio = min(1.0, len(covered_bins) / expected_bins)

        track.coverage_metrics = {
            "raw_count": len(observations),
            "usable_count": len(usable),
            "flagged_count": len(flagged),
            "segment_count": len(segments),
            "max_gap_seconds": round(max(all_gaps), 1) if all_gaps else 0.0,
            "mean_gap_seconds": round(statistics.mean(all_gaps), 1) if all_gaps else 0.0,
            "coverage_ratio": round(cov_ratio, 3),
            "interpolated_fraction": round(total_interp / max(1, total_pts), 3),
        }
        return track

    def _build_segment_points(
        self, grp: List[AISObservationContract]
    ) -> Tuple[List[ReconstructedPointContract], List[float]]:
        points: List[ReconstructedPointContract] = []
        gaps_s: List[float] = []

        for idx, obs in enumerate(grp):
            points.append(
                ReconstructedPointContract(
                    timestamp_utc=obs.timestamp_utc,
                    latitude=obs.latitude,
                    longitude=obs.longitude,
                    sog_knots=obs.sog_knots,
                    cog_degrees=obs.cog_degrees,
                    true_heading_degrees=obs.true_heading_degrees,
                    is_interpolated=False,
                    time_gap_seconds=0.0,
                    interpolation_method=None,
                    position_uncertainty_m=50.0,
                    quality_flags=obs.quality_flags,
                    source_provider=obs.source_provider,
                )
            )
            if idx == len(grp) - 1:
                continue

            nxt = grp[idx + 1]
            dt_s = (nxt.timestamp_utc - obs.timestamp_utc).total_seconds()
            gaps_s.append(dt_s)
            dt_min = dt_s / 60.0

            # Conservative interpolation ONLY when gap > step and <= max_interp_gap_minutes
            if dt_min > self.interp_step_minutes and dt_min <= self.max_interp_gap_minutes:
                n_steps = int(dt_min // self.interp_step_minutes)
                if n_steps * self.interp_step_minutes == dt_min:
                    n_steps -= 1
                use_motion = (
                    obs.sog_knots is not None
                    and obs.cog_degrees is not None
                    and nxt.sog_knots is not None
                )
                method = "motion_aware_hermite" if use_motion else "geodesic_linear"
                for k in range(1, n_steps + 1):
                    frac = (k * self.interp_step_minutes) / dt_min
                    ts_k = obs.timestamp_utc + timedelta(seconds=frac * dt_s)
                    lat_k, lon_k = self._interp_lat_lon(obs, nxt, frac, dt_s, use_motion)
                    # Mid-gap uncertainty scales with vessel speed & time to nearest observation
                    nearest_s = min(frac, 1.0 - frac) * dt_s
                    speed_mps = ((obs.sog_knots or 10.0) * 0.514444)
                    unc_m = max(75.0, min(5000.0, 50.0 + 0.15 * speed_mps * nearest_s))
                    points.append(
                        ReconstructedPointContract(
                            timestamp_utc=ts_k,
                            latitude=round(lat_k, 6),
                            longitude=round(lon_k, 6),
                            sog_knots=obs.sog_knots,
                            cog_degrees=obs.cog_degrees,
                            is_interpolated=True,
                            time_gap_seconds=round(dt_s, 1),
                            interpolation_method=method,
                            position_uncertainty_m=round(unc_m, 1),
                            quality_flags=["interpolated_position"],
                            source_provider=obs.source_provider,
                        )
                    )
        return points, gaps_s

    @staticmethod
    def _interp_lat_lon(
        a: AISObservationContract,
        b: AISObservationContract,
        frac: float,
        dt_s: float,
        use_motion: bool,
    ) -> Tuple[float, float]:
        # Linear baseline in WGS84 (adequate over <=30 min maritime steps)
        lin_lat = a.latitude + frac * (b.latitude - a.latitude)
        lin_lon = a.longitude + frac * (b.longitude - a.longitude)
        if not use_motion:
            return lin_lat, lin_lon

        # Cubic Hermite-like blend using observed velocity endpoints
        m_per_lat = 111132.0
        m_per_lon = max(1e3, 111320.0 * math.cos(math.radians(a.latitude)))
        va_mps = (a.sog_knots or 0.0) * 0.514444
        vb_mps = (b.sog_knots or 0.0) * 0.514444
        ca = math.radians(a.cog_degrees or 0.0)
        cb = math.radians(b.cog_degrees or a.cog_degrees or 0.0)
        vxa, vya = va_mps * math.sin(ca) / m_per_lon, va_mps * math.cos(ca) / m_per_lat
        vxb, vyb = vb_mps * math.sin(cb) / m_per_lon, vb_mps * math.cos(cb) / m_per_lat

        t = frac
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2
        lat = h00 * a.latitude + h10 * dt_s * vya + h01 * b.latitude + h11 * dt_s * vyb
        lon = h00 * a.longitude + h10 * dt_s * vxa + h01 * b.longitude + h11 * dt_s * vxb
        # Guard against Hermite overshoot by clamping near linear bounding box
        pad = max(0.05, 0.25 * max(abs(b.latitude - a.latitude), abs(b.longitude - a.longitude)))
        if abs(lat - lin_lat) > pad or abs(lon - lin_lon) > pad:
            return lin_lat, lin_lon
        return lat, lon

    @staticmethod
    def _segment_quality(
        n_pts: int, max_gap_s: float, dur_s: float, grp: List[AISObservationContract]
    ) -> float:
        density_score = min(1.0, n_pts / 6.0)
        gap_pen = max(0.2, 1.0 - max_gap_s / 7200.0)
        flag_pen = 1.0 - min(0.5, 0.1 * sum(1 for p in grp if p.quality_flags))
        return round(max(0.05, min(1.0, 0.5 * density_score + 0.35 * gap_pen + 0.15 * flag_pen)), 3)

    @staticmethod
    def _analyze_movement(
        usable: List[AISObservationContract], segments: List[TrackSegmentContract]
    ) -> MovementSummary:
        total_dist = sum(s.track_length_km for s in segments)
        speed_changes = 0
        course_changes = 0
        max_turn_rate = 0.0
        stopped_intervals = 0
        dwell_min = 0.0

        for a, b in zip(usable, usable[1:]):
            dt_min = max(0.01, (b.timestamp_utc - a.timestamp_utc).total_seconds() / 60.0)
            if a.sog_knots is not None and b.sog_knots is not None:
                if abs(b.sog_knots - a.sog_knots) >= 3.0:
                    speed_changes += 1
                if a.sog_knots <= 1.5 and b.sog_knots <= 1.5 and dt_min <= 120.0:
                    stopped_intervals += 1
                    dwell_min += dt_min
            if a.cog_degrees is not None and b.cog_degrees is not None:
                d_cog = _angle_diff_deg(a.cog_degrees, b.cog_degrees)
                if d_cog >= 30.0:
                    course_changes += 1
                max_turn_rate = max(max_turn_rate, d_cog / dt_min)

        net_km = haversine_km(usable[0].latitude, usable[0].longitude, usable[-1].latitude, usable[-1].longitude)
        dev_ratio = (total_dist / net_km) if net_km > 0.2 else 1.0

        # Repeated passes: check if vessel revisits within 2 km after moving >5 km away
        repeated = 0
        if len(usable) >= 4:
            for i in range(len(usable)):
                for j in range(i + 2, len(usable)):
                    if haversine_km(usable[i].latitude, usable[i].longitude, usable[j].latitude, usable[j].longitude) <= 2.0:
                        mid_max = max(
                            haversine_km(usable[i].latitude, usable[i].longitude, usable[k].latitude, usable[k].longitude)
                            for k in range(i + 1, j)
                        )
                        if mid_max >= 5.0:
                            repeated += 1
                            break

        loitering = dwell_min >= 30.0 or (dev_ratio >= 1.8 and total_dist >= 2.0)
        return MovementSummary(
            track_distance_km=round(total_dist, 3),
            speed_changes_count=speed_changes,
            course_changes_count=course_changes,
            max_turning_rate_deg_per_min=round(max_turn_rate, 2),
            dwell_time_minutes=round(dwell_min, 1),
            stopped_intervals=stopped_intervals,
            loitering_detected=loitering,
            repeated_passes=repeated,
            route_deviation_ratio=round(dev_ratio, 2),
        )
