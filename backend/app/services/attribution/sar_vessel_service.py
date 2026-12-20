"""
Optional SAR Vessel Detection & AIS Matching Adapter (Phase 6).

MARINeX does not include an independently trained SAR ship-detection model or
ship bounding-box training corpus; therefore, this module queries Global Fishing Watch
4Wings (`public-global-sar-presence:latest`) or accepts externally supplied validated
SAR ship detections and matches them to AIS positions near satellite acquisition time.

An unmatched SAR detection is NOT proof of illegal activity, and a missed SAR detection
does NOT prove a vessel was absent.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from app.services.ais.gfw_provider import GFWAISProvider
from app.services.ais.track_reconstruction import ReconstructedTrack
from app.utils.geo import haversine_km


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SarVesselService:
    """Fetches/normalizes external SAR vessel detections and matches against AIS tracks."""

    def __init__(self, gfw_provider: Optional[GFWAISProvider] = None):
        self.gfw = gfw_provider

    def fetch_external_detections(
        self,
        *,
        bounding_box: List[float],
        acquisition_time_utc: datetime,
        window_hours: float = 12.0,
    ) -> Dict[str, Any]:
        if not self.gfw or not self.gfw.is_configured:
            return {
                "available": False,
                "source": "none",
                "detections": [],
                "note": "No SAR vessel detection provider configured (GFW_API_TOKEN absent).",
            }
        t_acq = _utc(acquisition_time_utc)
        t0 = t_acq - timedelta(hours=window_hours)
        t1 = t_acq + timedelta(hours=window_hours)
        try:
            raw = self.gfw.get_sar_vessel_detections(bounding_box, t0, t1)
            return {
                "available": True,
                "source": "gfw_4wings_sar_presence",
                "detections": raw,
                "note": "GFW 4Wings Sentinel-1 SAR vessel presence detections.",
            }
        except Exception as exc:
            return {
                "available": False,
                "source": "gfw_4wings_sar_presence",
                "detections": [],
                "note": f"GFW SAR vessel query failed: {exc}",
            }

    @staticmethod
    def match_detections_to_tracks(
        *,
        detections: List[Dict[str, Any]],
        tracks: Dict[str, ReconstructedTrack],
        acquisition_time_utc: datetime,
        max_distance_km: float = 5.0,
        max_time_diff_minutes: float = 60.0,
    ) -> Dict[str, Any]:
        t_acq = _utc(acquisition_time_utc)
        matched_pairs: List[Dict[str, Any]] = []
        unmatched_sar: List[Dict[str, Any]] = []
        ambiguous_matches: List[Dict[str, Any]] = []
        matched_vessel_ids: set[str] = set()

        for det in detections:
            det_mmsi = det.get("mmsi")
            det_lat = det.get("latitude") or det.get("lat")
            det_lon = det.get("longitude") or det.get("lon")
            det_ts_raw = det.get("entryTimestamp") or det.get("timestamp")

            # Direct GFW MMSI match when SAR-presence record already provides GFW-matched MMSI
            if det_mmsi and str(det_mmsi).isdigit():
                mmsi_int = int(det_mmsi)
                hit_vid = next((vid for vid, tr in tracks.items() if tr.mmsi == mmsi_int), None)
                if hit_vid:
                    matched_vessel_ids.add(hit_vid)
                    matched_pairs.append({
                        "vessel_id": hit_vid,
                        "mmsi": mmsi_int,
                        "match_type": "GFW_SAR_IDENTITY",
                        "distance_km": 0.0,
                        "confidence": 0.85,
                        "timestamp": det_ts_raw,
                    })
                    continue

            if det_lat is None or det_lon is None:
                unmatched_sar.append(det)
                continue

            # Spatial-temporal matching against AIS track positions near acquisition time
            candidates_near: List[Dict[str, Any]] = []
            for vid, tr in tracks.items():
                best_d = float("inf")
                best_dt_min = float("inf")
                for seg in tr.segments:
                    for pt in seg.points:
                        dt_m = abs((pt.timestamp_utc - t_acq).total_seconds()) / 60.0
                        if dt_m <= max_time_diff_minutes:
                            d = haversine_km(float(det_lat), float(det_lon), pt.latitude, pt.longitude)
                            if d < best_d:
                                best_d = d
                                best_dt_min = dt_m
                if best_d <= max_distance_km:
                    candidates_near.append({
                        "vessel_id": vid,
                        "mmsi": tr.mmsi,
                        "distance_km": round(best_d, 3),
                        "time_diff_min": round(best_dt_min, 1),
                    })

            candidates_near.sort(key=lambda x: x["distance_km"])
            if len(candidates_near) == 1:
                m = candidates_near[0]
                matched_vessel_ids.add(m["vessel_id"])
                matched_pairs.append({
                    **m,
                    "match_type": "SPATIOTEMPORAL_AIS_SAR",
                    "confidence": round(max(0.3, 1.0 - m["distance_km"] / max_distance_km), 3),
                })
            elif len(candidates_near) > 1:
                ambiguous_matches.append({"detection": det, "candidates": candidates_near})
            else:
                unmatched_sar.append(det)

        ais_without_sar = [
            {"vessel_id": vid, "mmsi": tr.mmsi}
            for vid, tr in tracks.items()
            if vid not in matched_vessel_ids
        ]
        return {
            "matched_pairs": matched_pairs,
            "unmatched_sar_detections": unmatched_sar,
            "ais_without_sar": ais_without_sar,
            "ambiguous_matches": ambiguous_matches,
        }
