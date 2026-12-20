"""
7-Component Explainable Candidate Ranking, Evidence Separation & Abstention Engine (Phase 5).

Produces transparent investigative priority rankings while preserving raw metrics,
separating supporting vs contradictory vs missing evidence, and enforcing strict
abstention gates whenever evidence is inadequate, unverified, or ambiguous.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.schemas.attribution_contracts import (
    AbstentionReason,
    AttributionRunContract,
    CandidateAttributionContract,
    EventValidationTier,
    SevenFactorBreakdown,
    SpillEventContract,
)


BASELINE_COMPONENT_WEIGHTS: Dict[str, float] = {
    "spatial_compatibility": 0.28,
    "temporal_compatibility": 0.24,
    "drift_compatibility": 0.20,
    "ais_data_quality": 0.10,
    "movement_characteristics": 0.06,
    "sar_ais_correspondence": 0.06,
    "vessel_identity_reliability": 0.06,
}


class VesselRankingService:
    """Computes explainable candidate scores and evaluates abstention conditions."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        min_candidate_score: float = 50.0,
        tie_margin: float = 4.0,
        allow_unverified_upstream: bool = False,
    ):
        self.weights = dict(weights or BASELINE_COMPONENT_WEIGHTS)
        self.min_candidate_score = min_candidate_score
        self.tie_margin = tie_margin
        self.allow_unverified_upstream = allow_unverified_upstream

    def config_hash(self) -> str:
        payload = json.dumps(
            {
                "algo": settings.ATTRIBUTION_ALGO_VERSION,
                "weights": self.weights,
                "min_candidate_score": self.min_candidate_score,
                "tie_margin": self.tie_margin,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def score_and_rank(
        self,
        *,
        event: SpillEventContract,
        matched_candidates: Dict[str, Dict[str, Any]],
        ais_coverage_status: str,
        ais_providers_used: List[str],
        env_providers_used: List[str],
        search_window: Optional[Dict[str, Any]],
        drift_available: bool,
    ) -> AttributionRunContract:
        run_id = f"attr_run_{uuid.uuid4().hex[:12]}"

        # --- Upstream & Data Precondition Abstention Gates ---
        pre_abstain = self._check_preconditions(
            event=event, ais_coverage_status=ais_coverage_status
        )
        if pre_abstain is None and any(p.startswith("DEMO_SYNTHETIC_BASELINE") for p in env_providers_used):
            pre_abstain = (AbstentionReason.DRIFT_UNAVAILABLE, "Synthetic demo forcing cannot support an attribution conclusion.")
        if pre_abstain is not None:
            reason, detail = pre_abstain
            return AttributionRunContract(
                run_id=run_id,
                event_id=event.event_id,
                slick_id=event.slick_id,
                algorithm_version=settings.ATTRIBUTION_ALGO_VERSION,
                config_hash=self.config_hash(),
                ais_providers_used=ais_providers_used,
                env_providers_used=env_providers_used,
                ais_query_start_utc=search_window["t_start_utc"] if search_window else None,
                ais_query_end_utc=search_window["t_end_utc"] if search_window else None,
                ais_query_bbox=search_window["search_bbox"] if search_window else None,
                ais_coverage_status=ais_coverage_status,
                drift_status="AVAILABLE" if drift_available else "DRIFT_UNAVAILABLE",
                conclusion="ABSTAINED",
                abstention_reason=reason,
                conclusion_detail=detail,
                candidates=[],
            )

        scored: List[CandidateAttributionContract] = []
        for vid, m in matched_candidates.items():
            scored.append(self._score_one(event=event, vid=vid, match=m))

        # Deterministic sorting + tie breaking: ranking_score desc, CPA dist asc, AIS quality desc, mmsi asc
        scored.sort(
            key=lambda c: (
                -c.ranking_score,
                c.closest_approach_km if c.closest_approach_km is not None else 9999.0,
                -c.components.ais_data_quality,
                c.mmsi,
            )
        )
        for idx, cand in enumerate(scored, start=1):
            cand.rank = idx

        conclusion, reason, detail = self._evaluate_post_abstention(
            candidates=scored, drift_available=drift_available
        )

        return AttributionRunContract(
            run_id=run_id,
            event_id=event.event_id,
            slick_id=event.slick_id,
            algorithm_version=settings.ATTRIBUTION_ALGO_VERSION,
            config_hash=self.config_hash(),
            ais_providers_used=ais_providers_used,
            env_providers_used=env_providers_used,
            ais_query_start_utc=search_window["t_start_utc"] if search_window else None,
            ais_query_end_utc=search_window["t_end_utc"] if search_window else None,
            ais_query_bbox=search_window["search_bbox"] if search_window else None,
            ais_coverage_status=ais_coverage_status,
            drift_status="AVAILABLE" if drift_available else "DRIFT_UNAVAILABLE",
            conclusion=conclusion,
            abstention_reason=reason,
            conclusion_detail=detail,
            candidates=scored,
        )

    def _check_preconditions(
        self, *, event: SpillEventContract, ais_coverage_status: str
    ) -> Optional[tuple[AbstentionReason, str]]:
        if (
            event.event_validation_tier == EventValidationTier.UNVERIFIED_MODEL_DETECTION
            and not self.allow_unverified_upstream
        ):
            return (
                AbstentionReason.UNVERIFIED_UPSTREAM_DETECTION,
                "Upstream spill detection is UNVERIFIED_MODEL_DETECTION; human or independent verification required before vessel attribution.",
            )
        if not event.acquisition.georeferenced or not event.geometry.bounding_box:
            return (
                AbstentionReason.MISSING_GEOREFERENCING,
                "Spill event lacks valid CRS/georeferencing; geographic vessel attribution is blocked.",
            )
        if not (event.acquisition.acquisition_center_utc or event.detection_timestamp_utc):
            return (
                AbstentionReason.MISSING_ACQUISITION_TIME,
                "Satellite acquisition UTC timestamp is unavailable; temporal AIS correlation cannot proceed.",
            )
        if ais_coverage_status in ("NO_AIS_PROVIDER_CONFIGURED", "NO_AIS_OBSERVATION_IN_WINDOW", "AIS_TRACKS_INCOMPLETE"):
            return (
                AbstentionReason.NO_AIS_COVERAGE,
                f"No usable AIS observations available in the search window ({ais_coverage_status}).",
            )
        if ais_coverage_status == "AIS_TRACKS_RESTRICTED_GFW_EVENTS_ONLY":
            return (
                AbstentionReason.AIS_TRACKS_RESTRICTED,
                "Configured AIS provider (GFW) restricts raw track access (HTTP 403); local AIS archive required for track matching.",
            )
        return None

    def _score_one(
        self, *, event: SpillEventContract, vid: str, match: Dict[str, Any]
    ) -> CandidateAttributionContract:
        best_h = match["best_hypothesis"]
        cov = match["coverage_metrics"]
        mov = match["movement"]
        ident = match["identity"]
        fwd = match["forward_drift"]
        sar = match["sar_match"]
        gfw_evs = match["gfw_events"]

        mmsi = ident.mmsi if ident else int(vid.replace("vessel_", "")) if vid.replace("vessel_", "").isdigit() else 0
        vname = ident.vessel_name if ident else f"MMSI {mmsi}"
        vtype = ident.vessel_type if ident else "Unknown"
        flag = ident.flag if ident else "Unknown"
        imo = ident.imo if ident else None

        s_spatial = float(best_h["spatial_score"])
        s_temporal = float(best_h["temporal_score"])

        # C. Drift compatibility (null if drift unavailable)
        s_drift: Optional[float] = None
        if match["drift_available"]:
            hyp_bonus = min(1.0, match["compatible_hypothesis_count"] / max(1, len(match["all_hypotheses"])))
            if fwd and fwd.get("available"):
                fwd_score = 100.0 * min(1.0, 0.7 * fwd["containment"] + 0.3 * fwd["iou"] * 2.0)
                s_drift = round(0.55 * fwd_score + 0.45 * (0.5 * s_spatial + 50.0 * hyp_bonus), 2)
            else:
                s_drift = round(0.65 * s_spatial + 35.0 * hyp_bonus, 2)

        # D. AIS quality
        cov_ratio = float(cov.get("coverage_ratio", 0.0))
        interp_frac = float(cov.get("interpolated_fraction", 0.0))
        max_gap_h = (cov.get("max_gap_seconds") or 0.0) / 3600.0
        s_ais = 100.0 * (0.55 * cov_ratio + 0.25 * (1.0 - interp_frac) + 0.20 * max(0.0, 1.0 - max_gap_h / 6.0))
        s_ais = round(max(0.0, min(100.0, s_ais)), 2)

        # E. Movement context (bounded contextual indicator, never guilt)
        s_mov = 30.0
        if best_h["dwell_minutes"] >= 15.0:
            s_mov += 20.0
        if mov.loitering_detected:
            s_mov += 15.0
        if mov.speed_changes_count >= 1 or mov.course_changes_count >= 1:
            s_mov += 15.0
        if mov.repeated_passes >= 1:
            s_mov += 10.0
        if any(ev.get("type") in ("gap", "loitering") for ev in gfw_evs):
            s_mov += 10.0
        s_mov = round(min(100.0, s_mov), 2)

        # F. SAR/AIS correspondence (null when SAR detections unavailable)
        s_sar: Optional[float] = None
        sar_status = "NOT_AVAILABLE"
        if sar is not None:
            sar_status = sar.get("status", "UNMATCHED")
            if sar_status == "MATCHED":
                s_sar = round(100.0 * float(sar.get("confidence", 0.8)), 2)
            elif sar_status == "UNMATCHED_AIS":
                s_sar = 35.0

        # G. Vessel identity reliability
        if ident:
            s_ident = round(100.0 * ident.identity_confidence, 2)
        else:
            s_ident = 40.0

        # Weighted aggregate normalized over available (non-null) components
        comp_values = {
            "spatial_compatibility": s_spatial,
            "temporal_compatibility": s_temporal,
            "drift_compatibility": s_drift,
            "ais_data_quality": s_ais,
            "movement_characteristics": s_mov,
            "sar_ais_correspondence": s_sar,
            "vessel_identity_reliability": s_ident,
        }
        active_w = sum(self.weights[k] for k, v in comp_values.items() if v is not None)
        raw_sum = sum(self.weights[k] * v for k, v in comp_values.items() if v is not None)
        ranking_score = round(max(0.0, min(100.0, raw_sum / max(1e-6, active_w))), 1)

        # Separate Positive, Contradictory, and Missing Evidence
        pos_ev: List[str] = []
        con_ev: List[str] = []
        miss_ev: List[str] = []

        cpa_pt = best_h["cpa_point"]
        if best_h["intersects_origin"]:
            pos_ev.append(
                f"Track intersected the 95% origin uncertainty polygon for the {best_h['duration_hours']:.1f}h age hypothesis."
            )
        elif best_h["min_poly_dist_km"] <= 5.0:
            pos_ev.append(
                f"Closest approach was {best_h['min_poly_dist_km']:.2f} km from the plausible origin region."
            )
        else:
            con_ev.append(
                f"Track remained {best_h['min_poly_dist_km']:.2f} km outside every plausible origin region."
            )

        if best_h["has_window_coverage"] and best_h["time_delta_minutes"] <= 90.0:
            pos_ev.append(
                f"Observed near origin within {best_h['time_delta_minutes']:.1f} min of hypothesis release time."
            )
        elif not best_h["has_window_coverage"]:
            miss_ev.append("Vessel AIS track does not cover the estimated release-time window.")
        else:
            con_ev.append(
                f"Temporal offset of {best_h['time_delta_minutes']:.1f} min exceeds expected release window."
            )

        if fwd and fwd.get("available"):
            if fwd["containment"] >= 0.20:
                pos_ev.append(
                    f"Forward drift from CPA overlaps {fwd['containment']:.0%} of observed slick footprint."
                )
            else:
                con_ev.append(
                    f"Forward drift from CPA shows low overlap ({fwd['containment']:.0%}) with observed slick."
                )
        elif not match["drift_available"]:
            miss_ev.append("Historical wind/current drift modeling unavailable; drift compatibility omitted.")

        if best_h["cpa_is_interpolated"]:
            con_ev.append("Closest approach relies on an interpolated position rather than direct AIS reception.")
        if cov_ratio < 0.4:
            miss_ev.append(f"Sparse AIS coverage ({cov_ratio:.0%}) across the search window.")
        if ident and ident.identity_conflicts:
            con_ev.extend(ident.identity_conflicts)
        if sar is None:
            miss_ev.append("Independent SAR vessel detection correspondence unavailable.")
        elif sar_status == "MATCHED":
            pos_ev.append("Corroborated by SAR vessel detection near satellite acquisition time.")
        if gfw_evs:
            pos_ev.append(f"GFW recorded {len(gfw_evs)} maritime event(s) ({', '.join(sorted({e.get('type','') for e in gfw_evs}))}).")

        # Uncertainty & confidence classification
        if ranking_score >= 75.0 and len(miss_ev) <= 1 and not best_h["cpa_is_interpolated"]:
            conf_tier = "HIGH"
            unc_tier = "LOW_UNCERTAINTY"
        elif ranking_score >= 50.0:
            conf_tier = "MEDIUM"
            unc_tier = "MODERATE_UNCERTAINTY"
        elif ranking_score >= 25.0:
            conf_tier = "LOW"
            unc_tier = "HIGH_UNCERTAINTY"
        else:
            conf_tier = "EXCLUDED"
            unc_tier = "HIGH_UNCERTAINTY"

        return CandidateAttributionContract(
            candidate_id=f"cand_{event.event_id[:12]}_{mmsi}",
            event_id=event.event_id,
            vessel_id=vid,
            mmsi=mmsi,
            imo=imo,
            vessel_name=vname,
            vessel_type=vtype,
            flag=flag,
            rank=1,
            ranking_score=ranking_score,
            uncertainty_tier=unc_tier,
            confidence_tier=conf_tier,
            closest_approach_km=best_h["min_poly_dist_km"],
            time_of_closest_approach_utc=cpa_pt.timestamp_utc if cpa_pt else None,
            cpa_is_interpolated=best_h["cpa_is_interpolated"],
            time_offset_minutes=best_h["time_delta_minutes"],
            dwell_in_origin_minutes=best_h["dwell_minutes"],
            track_coverage_ratio=cov_ratio,
            drift_overlap_score=s_drift,
            sar_match_status=sar_status,
            components=SevenFactorBreakdown(
                spatial_compatibility=s_spatial,
                temporal_compatibility=s_temporal,
                drift_compatibility=s_drift,
                ais_data_quality=s_ais,
                movement_characteristics=s_mov,
                sar_ais_correspondence=s_sar,
                vessel_identity_reliability=s_ident,
            ),
            raw_metrics={
                "min_cent_dist_km": best_h["min_cent_dist_km"],
                "best_age_hypothesis_hours": best_h["duration_hours"],
                "compatible_hypothesis_count": match["compatible_hypothesis_count"],
                "forward_drift": fwd,
                "movement": mov.__dict__,
                "coverage": cov,
            },
            positive_evidence=pos_ev,
            contradictory_evidence=con_ev,
            missing_evidence=miss_ev,
        )

    def _evaluate_post_abstention(
        self, *, candidates: List[CandidateAttributionContract], drift_available: bool
    ) -> tuple[str, AbstentionReason, str]:
        if not candidates:
            return (
                "NO_RELIABLE_CANDIDATE",
                AbstentionReason.NO_CANDIDATE_IN_WINDOW,
                "No candidate vessel tracks intersected the spatial-temporal search region.",
            )
        top = candidates[0]
        if top.ranking_score < self.min_candidate_score or (
            top.components.spatial_compatibility < 30.0 or top.components.temporal_compatibility < 30.0
        ):
            return (
                "INSUFFICIENT_EVIDENCE",
                AbstentionReason.WEAK_EVIDENCE_ONLY,
                f"Top candidate ({top.vessel_name}, score {top.ranking_score:.1f}) does not meet minimum spatial/temporal evidence threshold ({self.min_candidate_score}).",
            )
        if len(candidates) >= 2 and abs(candidates[0].ranking_score - candidates[1].ranking_score) <= self.tie_margin:
            return (
                "INSUFFICIENT_EVIDENCE",
                AbstentionReason.AMBIGUOUS_TIED_CANDIDATES,
                f"Multiple candidates ({candidates[0].vessel_name} {candidates[0].ranking_score:.1f} vs {candidates[1].vessel_name} {candidates[1].ranking_score:.1f}) are indistinguishable within uncertainty margin.",
            )
        if not drift_available and top.confidence_tier != "HIGH":
            return (
                "INSUFFICIENT_EVIDENCE",
                AbstentionReason.DRIFT_UNAVAILABLE,
                "Environmental drift forcing was unavailable; limited proximity correlation cannot establish strong attribution.",
            )
        return (
            "CANDIDATE_IDENTIFIED",
            AbstentionReason.NONE,
            f"Candidate {top.vessel_name} (MMSI {top.mmsi}, score {top.ranking_score:.1f}/100) prioritized for further investigation; score reflects compatibility, not causal proof.",
        )
