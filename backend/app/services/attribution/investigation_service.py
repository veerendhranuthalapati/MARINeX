"""
End-to-End Vessel Identification & Oil-Spill Source Attribution Investigation Service.

Coordinates:
  1. SpillEvent validation & search-window generation
  2. Multi-age Lagrangian drift hindcasting (when historical forcing available)
  3. Multi-provider AIS retrieval (local CSV/Parquet + GFW v3) & track reconstruction
  4. Optional GFW 4Wings SAR vessel detection correspondence
  5. 7-component candidate matching, ranking, abstention, and DB/evidence persistence
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.status import StatusLabel, make_provenance
from app.models.attribution import VesselCandidate
from app.models.attribution_run import AttributionRun
from app.models.spill_event import SpillEvent
from app.models.vessel import Vessel, VesselTrackSegment
from app.repositories.evidence_repo import json_safe
from app.services.ais.composite_provider import CompositeAISProvider
from app.services.ais.csv_provider import CSVAISProvider
from app.services.ais.gfw_provider import GFWAISProvider
from app.services.ais.parquet_provider import ParquetAISProvider
from app.services.ais.track_reconstruction import ReconstructedTrack, VesselTrackService
from app.services.attribution.candidate_generator import generate_candidate_tracks
from app.services.attribution.matcher import VesselMatchingService
from app.services.attribution.ranking import VesselRankingService
from app.services.attribution.sar_vessel_service import SarVesselService
from app.services.drift.service import LagrangianEnsembleDriftEngine
from app.services.environmental.service import EnvironmentalService
from app.services.evidence import EvidenceService
from app.services.spill_event.service import SpillEventService
from app.schemas.attribution_contracts import (
    AbstentionReason,
    AttributionRunContract,
    EventValidationTier,
    SpillEventContract,
)


def build_default_ais_provider() -> CompositeAISProvider:
    primary = None
    pilot_requested = bool(settings.MARINEX_PILOT_ID.strip() or settings.MARINEX_PILOT_DATA_ROOT.strip())
    parquet_dir = settings.PARQUET_AIS_DIR.strip()
    if not parquet_dir and settings.MARINEX_PILOT_DATA_ROOT.strip():
        parquet_dir = str(Path(settings.MARINEX_PILOT_DATA_ROOT) / "processed" / "ais")
    if parquet_dir:
        pq = ParquetAISProvider(parquet_dir, source_name="pilot_parquet_ais" if pilot_requested else "local_parquet_ais")
        if pq.is_available:
            primary = pq
    if primary is None and not pilot_requested:
        csv_p = CSVAISProvider()
        if csv_p._df is not None and not csv_p._df.empty:
            primary = csv_p
    gfw = GFWAISProvider() if settings.GFW_API_TOKEN else None
    return CompositeAISProvider(primary_track_provider=primary, gfw_provider=gfw)


class AttributionInvestigationService:
    """Runs reproducible multi-hypothesis vessel attribution and persists audit records."""

    def __init__(
        self,
        *,
        ais_provider: Optional[CompositeAISProvider] = None,
        env_service: Optional[EnvironmentalService] = None,
        drift_engine: Optional[LagrangianEnsembleDriftEngine] = None,
        track_service: Optional[VesselTrackService] = None,
        ranking_service: Optional[VesselRankingService] = None,
    ):
        self.ais_provider = ais_provider or build_default_ais_provider()
        self.env_service = env_service or EnvironmentalService()
        self.drift_engine = drift_engine or LagrangianEnsembleDriftEngine()
        self.track_service = track_service or VesselTrackService()
        self.ranking_service = ranking_service or VesselRankingService()
        self.matcher = VesselMatchingService(drift_engine=self.drift_engine)

    def run_for_event(
        self,
        *,
        event: SpillEventContract,
        db: Optional[Session] = None,
        incident_id: Optional[str] = None,
        drift_buffer_km: float = 25.0,
        allow_demo_env_fallback: bool = False,
        env_provider: Optional[Any] = None,
        sar_detections_override: Optional[List[Dict[str, Any]]] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        # 1. Check upstream event preconditions early
        search_win = SpillEventService.build_search_window(event, drift_buffer_km=drift_buffer_km)
        if not search_win:
            run = self.ranking_service.score_and_rank(
                event=event,
                matched_candidates={},
                ais_coverage_status="UNKNOWN",
                ais_providers_used=[],
                env_providers_used=[],
                search_window=None,
                drift_available=False,
            )
            if persist and db is not None:
                self._persist_run(db=db, event=event, run=run, tracks={}, drift_bundle=None, incident_id=incident_id)
            return {"event": event, "run": run, "drift": None, "tracks": {},
                    "identities": {}, "gfw_events": [], "sar_matching": None, "search_window": None}

        # 2. Environmental forcing + Multi-age Drift Hindcast
        cent = event.geometry.centroid
        forcing_bundle = self.env_service.build_forcing_function(
            slick_id=event.slick_id or event.event_id,
            lat=cent[1],
            lon=cent[0],
            t_start=search_win["t_start_utc"],
            t_end=search_win["t_end_utc"],
            env_provider=env_provider,
            allow_demo_fallback=allow_demo_env_fallback,
        )

        drift_bundle: Optional[Dict[str, Any]] = None
        drift_hypotheses: List[Dict[str, Any]] = []
        origin_hulls: List[List[List[float]]] = []
        if forcing_bundle["available"] and forcing_bundle["forcing_fn"] is not None:
            seed_pts = self._extract_seed_points(event)
            acq_utc = event.acquisition.acquisition_center_utc or event.detection_timestamp_utc
            age_list = [h.plausible_age_hours for h in event.age_hypotheses] or [1.5, 4.0, 8.0]
            drift_bundle = self.drift_engine.simulate_multi_age_hindcast(
                slick_id=event.slick_id or event.event_id,
                seed_points=seed_pts,
                acquisition_time_utc=acq_utc,
                age_hours_list=age_list,
                forcing_fn=forcing_bundle["forcing_fn"],
            )
            drift_hypotheses = drift_bundle["hypotheses"]
            origin_hulls = [h["origin_hull_95"]["coordinates"][0] for h in drift_hypotheses]

        # 3. AIS Collection + Identity Resolution
        ais_bundle = self.ais_provider.collect_window_bundle(
            bounding_box=search_win["search_bbox"],
            start_time=search_win["t_start_utc"],
            end_time=search_win["t_end_utc"],
        )

        # 4. Candidate Generation & Track Reconstruction
        candidate_tracks = generate_candidate_tracks(
            event=event,
            observations=ais_bundle["observations"],
            mmsi_to_vessel_id=ais_bundle["mmsi_to_vessel_id"],
            search_window=search_win,
            origin_hulls=origin_hulls,
            track_service=self.track_service,
        )

        # 5. Optional SAR Vessel Matching (GFW 4Wings or supplied)
        sar_dets = (
            sar_detections_override
            if sar_detections_override is not None
            else ais_bundle.get("gfw_sar_detections", [])
        )
        sar_matching = None
        sar_by_vid: Dict[str, Dict[str, Any]] = {}
        if sar_dets and (event.acquisition.acquisition_center_utc or event.detection_timestamp_utc):
            acq_utc = event.acquisition.acquisition_center_utc or event.detection_timestamp_utc
            sar_matching = SarVesselService.match_detections_to_tracks(
                detections=sar_dets,
                tracks=candidate_tracks,
                acquisition_time_utc=acq_utc,
            )
            for mp in sar_matching["matched_pairs"]:
                sar_by_vid[mp["vessel_id"]] = {"status": "MATCHED", **mp}
            for un in sar_matching["ais_without_sar"]:
                sar_by_vid.setdefault(un["vessel_id"], {"status": "UNMATCHED_AIS"})

        # 6. Match each candidate across all drift hypotheses
        matched: Dict[str, Dict[str, Any]] = {}
        for vid, tr in candidate_tracks.items():
            matched[vid] = self.matcher.match_candidate(
                event=event,
                track=tr,
                identity=ais_bundle["identities"].get(vid),
                drift_hypotheses=drift_hypotheses,
                forcing_fn=forcing_bundle.get("forcing_fn"),
                gfw_events=ais_bundle.get("gfw_events", []),
                sar_match=sar_by_vid.get(vid),
            )

        # 7. Rank & evaluate abstention
        run = self.ranking_service.score_and_rank(
            event=event,
            matched_candidates=matched,
            ais_coverage_status=ais_bundle["coverage_status"],
            ais_providers_used=ais_bundle["providers_used"],
            env_providers_used=forcing_bundle.get("providers_used", []),
            search_window=search_win,
            drift_available=bool(drift_hypotheses),
        )

        if persist and db is not None:
            self._persist_run(
                db=db,
                event=event,
                run=run,
                tracks=candidate_tracks,
                drift_bundle=drift_bundle,
                incident_id=incident_id,
            )

        return {
            "event": event,
            "run": run,
            "drift": drift_bundle,
            "tracks": candidate_tracks,
            "identities": ais_bundle["identities"],
            "gfw_events": ais_bundle["gfw_events"],
            "sar_matching": sar_matching,
            "search_window": search_win,
        }

    @staticmethod
    def _extract_seed_points(event: SpillEventContract) -> List[List[float]]:
        geom = event.geometry.geometry_geojson or {}
        coords = geom.get("coordinates")
        if coords:
            ring = coords[0] if isinstance(coords[0][0], list) else coords
            if isinstance(ring[0][0], list):  # MultiPolygon
                ring = ring[0]
            pts = [[float(p[0]), float(p[1])] for p in ring]
            if event.geometry.centroid:
                pts.append(event.geometry.centroid)
            return pts[:40]
        return [event.geometry.centroid] if event.geometry.centroid else [[0.0, 0.0]]

    @staticmethod
    def _persist_run(
        *,
        db: Session,
        event: SpillEventContract,
        run: AttributionRunContract,
        tracks: Dict[str, ReconstructedTrack],
        drift_bundle: Optional[Dict[str, Any]],
        incident_id: Optional[str],
    ) -> None:
        # Upsert SpillEvent
        existing_ev = db.query(SpillEvent).filter(SpillEvent.id == event.event_id).first()
        if not existing_ev:
            ev_row = SpillEvent(
                id=event.event_id,
                scene_id=event.scene_id,
                slick_id=event.slick_id,
                incident_id=incident_id,
                source_record=event.source_record,
                source_product=event.source_product,
                model_run_id=event.model_run_id,
                detection_timestamp=event.detection_timestamp_utc,
                acquisition_start_utc=event.acquisition.acquisition_start_utc,
                acquisition_end_utc=event.acquisition.acquisition_end_utc,
                acquisition_center_utc=event.acquisition.acquisition_center_utc,
                review_status=event.review_status,
                event_validation_tier=event.event_validation_tier.value,
                event_confidence=event.event_confidence,
                event_type=event.event_type,
                crs=event.acquisition.crs,
                georeferenced=event.acquisition.georeferenced,
                geometry_geojson=json_safe(event.geometry.geometry_geojson),
                pixel_geometry=json_safe(event.geometry.pixel_geometry),
                centroid=json_safe(event.geometry.centroid),
                area_km2=event.geometry.area_km2,
                acquisition_meta=json_safe(event.acquisition.model_dump(mode="json")),
                detection_uncertainty=json_safe(event.detection_uncertainty.model_dump(mode="json")),
                age_hypotheses=json_safe([h.model_dump(mode="json") for h in event.age_hypotheses]),
                provenance=make_provenance(
                    source=event.acquisition.source_provenance or "MARINeX",
                    source_version="v2",
                    processing_stage="spill_event",
                ),
            )
            db.add(ev_row)

        # Persist AttributionRun
        run_row = AttributionRun(
            id=run.run_id,
            event_id=event.event_id,
            slick_id=event.slick_id,
            algorithm_version=run.algorithm_version,
            config_hash=run.config_hash,
            ais_providers_used=run.ais_providers_used,
            env_providers_used=run.env_providers_used,
            ais_query_start_utc=run.ais_query_start_utc,
            ais_query_end_utc=run.ais_query_end_utc,
            ais_query_bbox=run.ais_query_bbox,
            ais_coverage_status=run.ais_coverage_status,
            drift_status=run.drift_status,
            conclusion=run.conclusion,
            abstention_reason=run.abstention_reason.value,
            conclusion_detail=run.conclusion_detail,
            status="COMPLETED",
            results_json=json_safe(run.model_dump(mode="json")),
        )
        db.add(run_row)

        # Persist TrackSegments & Vessels
        for vid, tr in tracks.items():
            v_row = db.query(Vessel).filter(Vessel.mmsi == tr.mmsi).first()
            if not v_row:
                cand_match = next((c for c in run.candidates if c.mmsi == tr.mmsi), None)
                v_row = Vessel(
                    id=vid,
                    mmsi=tr.mmsi,
                    imo=cand_match.imo if cand_match else None,
                    vessel_name=cand_match.vessel_name if cand_match else f"MMSI {tr.mmsi}",
                    vessel_type=cand_match.vessel_type if cand_match else "Unknown",
                    flag=cand_match.flag if cand_match else "Unknown",
                )
                db.add(v_row)
                db.flush()

            for seg in tr.segments:
                seg_id = f"{run.run_id}_{seg.segment_id}"
                if not db.query(VesselTrackSegment).filter(VesselTrackSegment.id == seg_id).first():
                    db.add(
                        VesselTrackSegment(
                            id=seg_id,
                            vessel_id=v_row.id,
                            mmsi=tr.mmsi,
                            start_time=seg.start_time_utc,
                            end_time=seg.end_time_utc,
                            message_count=seg.message_count,
                            interpolated_count=seg.interpolated_count,
                            duration_seconds=seg.duration_seconds,
                            max_time_gap_seconds=seg.max_time_gap_seconds,
                            mean_speed_knots=seg.mean_speed_knots,
                            median_speed_knots=seg.median_speed_knots,
                            max_speed_knots=seg.max_speed_knots,
                            track_length_km=seg.track_length_km,
                            bounding_box=seg.bounding_box,
                            quality_score=seg.quality_score,
                            break_reason=seg.break_reason,
                            points_json=json_safe([p.model_dump(mode="json") for p in seg.points]),
                        )
                    )

        # Persist Candidates (linked to slick_id if available)
        if event.slick_id:
            for cand in run.candidates:
                v_row = db.query(Vessel).filter(Vessel.mmsi == cand.mmsi).first()
                cid = f"{run.run_id}_{cand.mmsi}"
                db.add(
                    VesselCandidate(
                        id=cid,
                        slick_id=event.slick_id,
                        vessel_id=v_row.id if v_row else cand.vessel_id,
                        run_id=run.run_id,
                        event_id=event.event_id,
                        proximity_score=cand.components.spatial_compatibility,
                        temporal_score=cand.components.temporal_compatibility,
                        trajectory_score=cand.components.drift_compatibility or 0.0,
                        behavior_score=cand.components.movement_characteristics,
                        drift_score=cand.components.drift_compatibility,
                        ais_quality_score=cand.components.ais_data_quality,
                        sar_match_score=cand.components.sar_ais_correspondence,
                        identity_score=cand.components.vessel_identity_reliability,
                        overall_score=cand.ranking_score,
                        rank=cand.rank,
                        confidence=cand.confidence_tier,
                        evidence=cand.positive_evidence,
                        positive_evidence=cand.positive_evidence,
                        contradictory_evidence=cand.contradictory_evidence,
                        missing_evidence=cand.missing_evidence,
                        uncertainty_tier=cand.uncertainty_tier,
                        algorithm_version=run.algorithm_version,
                        metrics=json_safe(cand.raw_metrics),
                        recommendation=run.conclusion_detail,
                    )
                )

        if incident_id:
            EvidenceService._record(
                db,
                incident_id=incident_id,
                stage="ATTRIBUTION_V2",
                source="MARINeX AttributionInvestigationService",
                source_version=run.algorithm_version,
                status_label=StatusLabel.CANDIDATE.value,
                confidence=(run.candidates[0].ranking_score / 100.0) if run.candidates else 0.0,
                timestamp=datetime.now(timezone.utc),
                title=f"Attribution v2 run ({run.conclusion})",
                summary=run.conclusion_detail,
                value=json_safe({
                    "run_id": run.run_id,
                    "conclusion": run.conclusion,
                    "abstention_reason": run.abstention_reason.value,
                    "candidate_count": len(run.candidates),
                    "config_hash": run.config_hash,
                }),
                provenance=make_provenance(
                    source="MARINeX",
                    source_version=run.algorithm_version,
                    processing_stage="attribution_v2",
                    config={"config_hash": run.config_hash, "ais_status": run.ais_coverage_status},
                ),
                related_entity_type="spill_event",
                related_entity_id=event.event_id,
            )
        db.commit()
