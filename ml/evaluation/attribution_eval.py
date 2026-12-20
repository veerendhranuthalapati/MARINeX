"""
Attribution Evaluation Harness & 5-Baseline Comparator (Phase 8).

Implements event-level leakage checks, candidate-generation recall, ranking metrics
(Top-1, Recall@3, Recall@5, MRR, MAP, False Attribution Rate, Abstention Rate, Coverage),
and head-to-head comparison against 5 naive-to-drift-aware baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class IncidentEvalCase:
    incident_id: str
    split: str  # TRAIN, VAL, TEST
    region: str
    event_time_utc: datetime
    confirmed_mmsi: Optional[int]  # None when unknown / negative control
    label_tier: str  # CONFIRMED_VESSEL, PROBABLE_VESSEL, UNKNOWN_VESSEL, NO_IDENTIFIED_VESSEL
    baseline_ranks: Dict[str, List[int]] = field(default_factory=dict)
    baseline_abstained: Dict[str, bool] = field(default_factory=dict)
    candidate_set_mmsis: Set[int] = field(default_factory=set)
    vessel_mmsis_involved: Set[int] = field(default_factory=set)


def validate_attribution_splits(
    cases: Sequence[IncidentEvalCase],
    *,
    forbid_vessel_overlap: bool = False,
) -> Dict[str, Any]:
    """Verify incident-level split isolation and check vessel-identity leakage."""
    by_split: Dict[str, Set[str]] = {}
    vessels_by_split: Dict[str, Set[int]] = {}
    for c in cases:
        sp = c.split.upper()
        by_split.setdefault(sp, set()).add(c.incident_id)
        vessels_by_split.setdefault(sp, set()).update(c.vessel_mmsis_involved)

    splits = sorted(by_split.keys())
    inc_overlaps: List[str] = []
    ves_overlaps: List[str] = []
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            inter_i = by_split[s1] & by_split[s2]
            if inter_i:
                inc_overlaps.append(f"{s1}<->{s2}: {sorted(inter_i)}")
            inter_v = vessels_by_split[s1] & vessels_by_split[s2]
            if inter_v:
                ves_overlaps.append(f"{s1}<->{s2}: {sorted(inter_v)}")

    ok = (len(inc_overlaps) == 0) and (not forbid_vessel_overlap or len(ves_overlaps) == 0)
    return {
        "passed": ok,
        "incident_overlaps": inc_overlaps,
        "vessel_identity_overlaps": ves_overlaps,
        "generalization_target": "unseen_vessels_and_incidents" if not ves_overlaps else "unseen_incidents_only",
    }


def evaluate_ranking_method(
    cases: Sequence[IncidentEvalCase],
    method_name: str,
) -> Dict[str, Any]:
    """Compute Top-1, Recall@3, Recall@5, MRR, MAP, Candidate Recall, False Attribution, Abstention."""
    labeled = [c for c in cases if c.confirmed_mmsi is not None and c.label_tier == "CONFIRMED_VESSEL"]
    n_labeled = len(labeled)
    n_total = len(cases)

    top1 = r3 = r5 = 0
    mrr_sum = 0.0
    ap_sum = 0.0
    cand_rec_hits = 0
    false_attr = 0
    abstained = 0

    for c in cases:
        is_abs = c.baseline_abstained.get(method_name, False)
        ranked = c.baseline_ranks.get(method_name, [])
        if is_abs or not ranked:
            abstained += 1

        if c.confirmed_mmsi is not None and c.label_tier == "CONFIRMED_VESSEL":
            if c.confirmed_mmsi in c.candidate_set_mmsis:
                cand_rec_hits += 1
            if not is_abs and ranked:
                if ranked[0] == c.confirmed_mmsi:
                    top1 += 1
                else:
                    false_attr += 1
                if c.confirmed_mmsi in ranked[:3]:
                    r3 += 1
                if c.confirmed_mmsi in ranked[:5]:
                    r5 += 1
                if c.confirmed_mmsi in ranked:
                    rank_pos = ranked.index(c.confirmed_mmsi) + 1
                    mrr_sum += 1.0 / rank_pos
                    ap_sum += 1.0 / rank_pos
        else:
            # Negative control / unknown vessel: predicting a vessel when none confirmed counts as false attribution
            if not is_abs and ranked:
                false_attr += 1

    denom = max(1, n_labeled)
    return {
        "method": method_name,
        "total_cases": n_total,
        "confirmed_cases": n_labeled,
        "top_1_accuracy": round(top1 / denom, 4),
        "recall_at_3": round(r3 / denom, 4),
        "recall_at_5": round(r5 / denom, 4),
        "mrr": round(mrr_sum / denom, 4),
        "mean_average_precision": round(ap_sum / denom, 4),
        "candidate_generation_recall": round(cand_rec_hits / denom, 4),
        "false_attribution_rate": round(false_attr / max(1, n_total), 4),
        "abstention_rate": round(abstained / max(1, n_total), 4),
        "coverage": round(1.0 - abstained / max(1, n_total), 4),
    }


def compare_baselines(cases: Sequence[IncidentEvalCase]) -> List[Dict[str, Any]]:
    """Evaluate all 5 required baseline tiers on the same incident cases."""
    methods = [
        "nearest_at_acquisition",
        "nearest_at_release",
        "closest_track_to_observed_spill",
        "track_vs_backtracked_origin",
        "drift_aware_7factor",
    ]
    return [evaluate_ranking_method(cases, m) for m in methods]
