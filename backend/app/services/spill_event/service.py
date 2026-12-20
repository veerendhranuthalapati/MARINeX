"""
Spill Event Extraction, Validation Tiering & Search Window Construction (Phase 3).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.schemas.attribution_contracts import (
    DetectionUncertainty,
    EventValidationTier,
    SatelliteAcquisitionMeta,
    SpillAgeHypothesis,
    SpillEventContract,
    SpillGeometryMeta,
)
from app.services.geospatial.georef import extract_geotiff_transform, mask_to_polygons
from app.utils.geo import (
    calculate_polygon_geodesic_area_km2,
    calculate_polygon_perimeter_km,
    geodesic_buffer_bbox,
)


def _utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def default_age_hypotheses(hours: Optional[List[float]] = None) -> List[SpillAgeHypothesis]:
    vals = sorted(set(hours or [1.5, 4.0, 8.0, 12.0]))
    return [
        SpillAgeHypothesis(
            hypothesis_id=f"age_{int(round(h * 60))}m",
            min_age_hours=max(0.25, h * 0.65),
            plausible_age_hours=h,
            max_age_hours=h * 1.45,
            method="configurable_multi_age_grid",
            uncertainty_hours=round(h * 0.4, 2),
        )
        for h in vals
    ]


class SpillEventService:
    """Builds validated SpillEventContract objects from slicks/scenes or GeoTIFF masks."""

    @staticmethod
    def build_from_slick_and_scene(
        *,
        slick: Any,
        scene: Optional[Any] = None,
        incident: Optional[Any] = None,
        validation_tier: Optional[EventValidationTier] = None,
        age_hours: Optional[List[float]] = None,
    ) -> SpillEventContract:
        acq_time = _utc(getattr(scene, "acquisition_time", None) or getattr(slick, "detected_at", None))
        scene_meta = (getattr(scene, "metadata_json", None) or {}) if scene else {}
        georef_flag = bool(getattr(slick, "geometry", None)) and (
            scene_meta.get("georeferenced", True) if scene_meta is not None else True
        )

        # Check explicit non-georeferenced marker on scene metadata (e.g., REAL_S1 NPZ cache)
        if scene_meta.get("georeferenced") is False:
            georef_flag = False

        crs = scene_meta.get("crs") or ("EPSG:4326" if georef_flag else None)
        geom_geojson = getattr(slick, "geometry", None) if georef_flag else None
        centroid = getattr(slick, "centroid", None) if georef_flag else None

        bbox = None
        if geom_geojson and geom_geojson.get("coordinates"):
            ring = geom_geojson["coordinates"][0]
            if ring and isinstance(ring[0], list) and isinstance(ring[0][0], (int, float)):
                lons = [p[0] for p in ring]
                lats = [p[1] for p in ring]
                bbox = [min(lons), min(lats), max(lons), max(lats)]

        tier = validation_tier
        if tier is None:
            scenario = getattr(incident, "scenario", "") if incident else ""
            if scenario == "VERIFIED_INCIDENT":
                tier = EventValidationTier.VERIFIED_INCIDENT
            elif scene_meta.get("human_validated") or (
                getattr(incident, "status", "") in ("ESCALATED", "HUMAN_REVIEWED")
            ):
                tier = EventValidationTier.HUMAN_REVIEWED_DETECTION
            elif getattr(slick, "detection_method", "") in ("MOCK", "SYNTHETIC_DEMO"):
                tier = EventValidationTier.MODEL_CANDIDATE
            elif (getattr(slick, "confidence", 0.0) or 0.0) >= 0.60:
                tier = EventValidationTier.MODEL_CANDIDATE
            else:
                tier = EventValidationTier.UNVERIFIED_MODEL_DETECTION

        attrs = getattr(slick, "attributes", None) or {}
        acq = SatelliteAcquisitionMeta(
            platform=scene_meta.get("platform") or (getattr(scene, "source", None) if scene else None),
            sensor=getattr(scene, "sensor", None) if scene else None,
            product_id=scene_meta.get("product_id") or (getattr(scene, "id", None) if scene else None),
            acquisition_start_utc=_utc(scene_meta.get("start_time")) or acq_time,
            acquisition_end_utc=_utc(scene_meta.get("stop_time")) or acq_time,
            acquisition_center_utc=acq_time,
            timestamp_precision_seconds=scene_meta.get("timestamp_precision_s", 15.0 if acq_time else None),
            polarization_channels=scene_meta.get("polarization", ["VV", "VH"]),
            incidence_angle_deg=scene_meta.get("incidence_angle_deg"),
            orbit_direction=scene_meta.get("flight_direction"),
            absolute_orbit_number=scene_meta.get("orbit_number"),
            pixel_spacing_m=getattr(scene, "resolution", None) if scene else None,
            crs=crs,
            geotransform=scene_meta.get("geotransform"),
            georeferenced=georef_flag,
            geolocation_uncertainty_m=scene_meta.get("geolocation_uncertainty_m", 25.0 if georef_flag else None),
            source_provenance=getattr(scene, "source", "unknown") if scene else "unknown",
        )

        geom = SpillGeometryMeta(
            crs=crs or "UNGEOREFERENCED",
            geometry_geojson=geom_geojson,
            pixel_geometry=attrs.get("pixel_geometry"),
            centroid=centroid,
            bounding_box=bbox,
            area_km2=getattr(slick, "area_km2", None),
            perimeter_km=getattr(slick, "perimeter_km", None),
            compactness=getattr(slick, "compactness", None),
            major_axis_km=getattr(slick, "length_km", None),
            minor_axis_km=getattr(slick, "width_km", None),
            orientation_deg=getattr(slick, "orientation_deg", None),
            fragment_count=attrs.get("fragment_count", 1 if geom_geojson else 0),
        )

        conf = float(getattr(slick, "confidence", 0.0) or 0.0)
        unc = DetectionUncertainty(
            mean_score=conf,
            median_score=attrs.get("median_score", conf),
            q25_score=attrs.get("q25_score"),
            q75_score=attrs.get("q75_score"),
            q90_score=attrs.get("q90_score"),
            model_checkpoint_id=attrs.get("model_checkpoint_id") or (getattr(incident, "ml_model_id", None) if incident else None),
            threshold_used=getattr(incident, "ml_threshold", None) if incident else None,
            upstream_method=getattr(slick, "detection_method", "UNKNOWN"),
            calibrated=bool(attrs.get("calibrated", False)),
            human_validated=tier in (EventValidationTier.VERIFIED_INCIDENT, EventValidationTier.HUMAN_REVIEWED_DETECTION),
        )

        return SpillEventContract(
            event_id=f"evt_{getattr(slick, 'id', uuid.uuid4().hex[:10])}",
            scene_id=getattr(scene, "id", None) if scene else getattr(slick, "scene_id", None),
            slick_id=getattr(slick, "id", None),
            source_record=scene_meta.get("source_record"),
            source_product=scene_meta.get("product_id"),
            model_run_id=attrs.get("detection_run_id"),
            detection_timestamp_utc=_utc(getattr(slick, "detected_at", None)),
            review_status=getattr(incident, "status", "UNREVIEWED") if incident else "UNREVIEWED",
            event_validation_tier=tier,
            event_confidence=round(conf, 4),
            acquisition=acq,
            geometry=geom,
            detection_uncertainty=unc,
            age_hypotheses=default_age_hypotheses(age_hours),
        )

    @staticmethod
    def build_from_geotiff_mask(
        *,
        event_id: str,
        tif_path: Optional[Path],
        binary_mask: np.ndarray,
        prob_map: Optional[np.ndarray] = None,
        acquisition_time_utc: Optional[datetime] = None,
        validation_tier: EventValidationTier = EventValidationTier.UNVERIFIED_MODEL_DETECTION,
        checkpoint_id: Optional[str] = None,
        threshold: Optional[float] = None,
        age_hours: Optional[List[float]] = None,
    ) -> SpillEventContract:
        gt = extract_geotiff_transform(tif_path) if tif_path else None
        poly_info = mask_to_polygons(
            binary_mask,
            affine=gt.affine if gt and gt.georeferenced else None,
            crs=gt.crs if gt and gt.georeferenced else None,
        )

        mask_bool = np.asarray(binary_mask) > 0
        mean_s = median_s = q25 = q75 = q90 = None
        if prob_map is not None and np.any(mask_bool):
            vals = np.asarray(prob_map, dtype=float)[mask_bool]
            mean_s = round(float(np.mean(vals)), 4)
            median_s = round(float(np.median(vals)), 4)
            q25, q75, q90 = [round(float(x), 4) for x in np.percentile(vals, [25, 75, 90])]

        acq_utc = _utc(acquisition_time_utc)
        acq = SatelliteAcquisitionMeta(
            product_id=tif_path.name if tif_path else None,
            acquisition_center_utc=acq_utc,
            acquisition_start_utc=acq_utc,
            acquisition_end_utc=acq_utc,
            raster_width_px=gt.width_px if gt else int(binary_mask.shape[1]),
            raster_height_px=gt.height_px if gt else int(binary_mask.shape[0]),
            pixel_spacing_m=gt.pixel_spacing_m if gt else None,
            crs=gt.crs if gt else None,
            geotransform=gt.affine if gt else None,
            georeferenced=bool(poly_info["georeferenced"]),
            geolocation_uncertainty_m=25.0 if poly_info["georeferenced"] else None,
            source_provenance=str(tif_path) if tif_path else "in_memory_mask",
        )

        geom = SpillGeometryMeta(
            crs=poly_info["crs"] or "PIXEL_SPACE_ONLY",
            geometry_geojson=poly_info["geometry_geojson"],
            pixel_geometry=poly_info["pixel_geometry"],
            centroid=poly_info["centroid"],
            bounding_box=poly_info["bounding_box"],
            area_km2=poly_info["area_km2"],
            perimeter_km=poly_info["perimeter_km"],
            fragment_count=poly_info["fragment_count"],
            fragment_geometries=poly_info["fragment_geometries"],
        )

        return SpillEventContract(
            event_id=event_id,
            source_product=tif_path.name if tif_path else None,
            detection_timestamp_utc=acq_utc,
            event_validation_tier=validation_tier,
            event_confidence=mean_s or 0.0,
            acquisition=acq,
            geometry=geom,
            detection_uncertainty=DetectionUncertainty(
                mean_score=mean_s,
                median_score=median_s,
                q25_score=q25,
                q75_score=q75,
                q90_score=q90,
                model_checkpoint_id=checkpoint_id,
                threshold_used=threshold,
                upstream_method="SEGMENTATION_MASK",
                calibrated=False,
                human_validated=validation_tier in (
                    EventValidationTier.VERIFIED_INCIDENT,
                    EventValidationTier.HUMAN_REVIEWED_DETECTION,
                ),
            ),
            age_hypotheses=default_age_hypotheses(age_hours),
        )

    @staticmethod
    def build_search_window(
        event: SpillEventContract,
        *,
        drift_buffer_km: float = 25.0,
        post_acq_hours: float = 2.0,
        pre_age_margin_hours: float = 2.0,
    ) -> Optional[Dict[str, Any]]:
        """Generate spatial bbox + UTC time search window across all age hypotheses."""
        acq_t = event.acquisition.acquisition_center_utc or event.detection_timestamp_utc
        if not acq_t or not event.acquisition.georeferenced or not event.geometry.bounding_box:
            return None
        max_age = max((h.max_age_hours for h in event.age_hypotheses), default=12.0)
        t_start = _utc(acq_t) - timedelta(hours=max_age + pre_age_margin_hours)
        t_end = _utc(acq_t) + timedelta(hours=post_acq_hours)

        geo_unc_km = (event.acquisition.geolocation_uncertainty_m or 50.0) / 1000.0
        ais_unc_km = 2.0
        total_buf_km = drift_buffer_km + geo_unc_km + ais_unc_km
        bbox = geodesic_buffer_bbox(event.geometry.bounding_box, total_buf_km)
        return {
            "search_bbox": [round(v, 5) for v in bbox],
            "search_radius_km": round(total_buf_km, 2),
            "buffer_rationale": (
                f"drift_spread({drift_buffer_km}km) + geo_unc({geo_unc_km:.2f}km) + ais_unc({ais_unc_km}km)"
            ),
            "t_start_utc": t_start,
            "t_end_utc": t_end,
            "max_age_hours": max_age,
        }
