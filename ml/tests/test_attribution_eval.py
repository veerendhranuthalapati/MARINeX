"""Tests for attribution evaluation harness, leakage audit, and 5-baseline comparison."""

from datetime import datetime, timezone

from ml.evaluation.attribution_eval import (
    IncidentEvalCase,
    compare_baselines,
    evaluate_ranking_method,
    validate_attribution_splits,
)


def test_split_leakage_and_vessel_identity_overlap():
    t0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    clean_cases = [
        IncidentEvalCase("inc_1", "TRAIN", "arabian", t0, 111000111, "CONFIRMED_VESSEL", vessel_mmsis_involved={111000111, 111000112}),
        IncidentEvalCase("inc_2", "TEST", "gom", t0, 222000222, "CONFIRMED_VESSEL", vessel_mmsis_involved={222000222, 222000223}),
    ]
    res = validate_attribution_splits(clean_cases, forbid_vessel_overlap=True)
    assert res["passed"] is True
    assert res["generalization_target"] == "unseen_vessels_and_incidents"

    leaky_cases = clean_cases + [
        IncidentEvalCase("inc_1", "TEST", "arabian", t0, 111000111, "CONFIRMED_VESSEL", vessel_mmsis_involved={111000111}),
    ]
    res_bad = validate_attribution_splits(leaky_cases, forbid_vessel_overlap=True)
    assert res_bad["passed"] is False
    assert res_bad["incident_overlaps"]


def test_five_baseline_comparison_and_metrics():
    t0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    cases = [
        IncidentEvalCase(
            incident_id="syn_1",
            split="TEST",
            region="synthetic",
            event_time_utc=t0,
            confirmed_mmsi=111,
            label_tier="CONFIRMED_VESSEL",
            candidate_set_mmsis={111, 222},
            baseline_ranks={
                "nearest_at_acquisition": [222, 111],
                "nearest_at_release": [111, 222],
                "closest_track_to_observed_spill": [222, 111],
                "track_vs_backtracked_origin": [111, 222],
                "drift_aware_7factor": [111, 222],
            },
        ),
        IncidentEvalCase(
            incident_id="syn_neg_control",
            split="TEST",
            region="synthetic",
            event_time_utc=t0,
            confirmed_mmsi=None,
            label_tier="NO_IDENTIFIED_VESSEL",
            candidate_set_mmsis={333},
            baseline_ranks={
                "nearest_at_acquisition": [333],
                "nearest_at_release": [333],
                "closest_track_to_observed_spill": [333],
                "track_vs_backtracked_origin": [333],
                "drift_aware_7factor": [],
            },
            baseline_abstained={"drift_aware_7factor": True},
        ),
    ]
    table = compare_baselines(cases)
    by_name = {r["method"]: r for r in table}
    assert by_name["drift_aware_7factor"]["top_1_accuracy"] == 1.0
    assert by_name["drift_aware_7factor"]["false_attribution_rate"] == 0.0
    assert by_name["drift_aware_7factor"]["abstention_rate"] == 0.5
    assert by_name["nearest_at_acquisition"]["top_1_accuracy"] == 0.0
    assert by_name["nearest_at_acquisition"]["false_attribution_rate"] == 1.0
