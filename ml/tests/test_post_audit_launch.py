import json
from pathlib import Path
from unittest import mock

import pytest

from ml.training.post_audit_campaign import (
    GATE_SPECS,
    LaunchRequest,
    gate_passes,
    resolve_gate,
    validate_launch,
    validate_preflight_document,
)


def _full_pass_gates():
    return {(legacy if legacy.startswith("G") else gid): {"status": "pass"}
            for gid, legacy in GATE_SPECS}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "experiments/real_s1").mkdir(parents=True)
    (root / "experiments/real_s1/HOLD_BEFORE_R2").write_text("hold", encoding="utf-8")
    (root / "reports/post_audit_training").mkdir(parents=True)
    review = {
        "authorization": {"mode": "CONDITIONAL_EXECUTION"},
        "approved_run_ids": ["2026-12-02_control_pw_auto_seed42", "2026-12-02_pw30_seed42"],
    }
    (root / "reports/training_review_2026-12-02.json").write_text(json.dumps(review), encoding="utf-8")
    plan = {"candidates": {"C0": {"experiment_id": "2026-12-02_control_pw_auto_seed42"}}}
    (root / "reports/post_audit_training/experiment_plan.json").write_text(
        json.dumps(plan), encoding="utf-8"
    )
    pf = {
        "schema_version": "preflight_v2",
        "all_required_passed": True,
        "experiments_root": "experiments/runs",
        "gates": _full_pass_gates(),
    }
    (root / "reports/post_audit_training/preflight_results.json").write_text(json.dumps(pf), encoding="utf-8")
    return root


def test_resolve_legacy_gate_keys():
    gates = {"G04_ml_tests_full": {"status": "pass", "passed": 133}}
    ok, g = gate_passes(gates, "G04", "G04_ml_tests_full")
    assert ok
    assert g["passed"] == 133


def test_preflight_rejects_false_top_flag(repo):
    pf = json.loads((repo / "reports/post_audit_training/preflight_results.json").read_text())
    pf["all_required_passed"] = True
    pf["gates"]["G07_checkpoint_rng_recovery"] = {"status": "fail"}
    errs = validate_preflight_document(pf, repo)
    assert any("G07" in e for e in errs)


def test_launch_refused_when_preflight_false(repo):
    pf = json.loads((repo / "reports/post_audit_training/preflight_results.json").read_text())
    pf["all_required_passed"] = False
    (repo / "reports/post_audit_training/preflight_results.json").write_text(json.dumps(pf), encoding="utf-8")
    req = LaunchRequest("2026-12-02_control_pw_auto_seed42", Path("experiments/runs"), "C0")
    v = validate_launch(req, repo_root=repo, pid_alive=lambda _p: False)
    assert not v.allowed


def test_c0_blocked_on_STOP(repo):
    run = repo / "experiments/runs/2026-12-02_control_pw_auto_seed42"
    run.mkdir(parents=True)
    (run / "STOP").write_text("stop", encoding="utf-8")
    req = LaunchRequest("2026-12-02_control_pw_auto_seed42", Path("experiments/runs"), "C0")
    v = validate_launch(req, repo_root=repo)
    assert not v.allowed
    assert any("STOP" in r for r in v.reasons)


def test_c0_allowed(repo):
    req = LaunchRequest("2026-12-02_control_pw_auto_seed42", Path("experiments/runs"), "C0")
    v = validate_launch(req, repo_root=repo, pid_alive=lambda _p: False)
    assert v.allowed


def test_spawn_blocked_without_launch_permission(repo):
    from ml.training import post_audit_campaign as pac

    req = LaunchRequest("2026-12-02_control_pw_auto_seed42", Path("experiments/runs"), "C0")
    v = validate_launch(req, repo_root=repo, pid_alive=lambda _p: False)
    assert v.allowed
    hn = repo / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    hn.parent.mkdir(parents=True, exist_ok=True)
    hn.write_text('{"detector": "test", "windows": []}', encoding="utf-8")
    with mock.patch.object(pac, "detached", side_effect=AssertionError("must not spawn in unit test")):
        with pytest.raises(AssertionError):
            pac.spawn_training(req, repo, data_root=repo, verdict=v)


def test_c1_requires_c0_eval(repo):
    req = LaunchRequest("2026-12-02_pw30_seed42", Path("experiments/runs"), "C1")
    v = validate_launch(req, repo_root=repo, pid_alive=lambda _p: False)
    assert not v.allowed


def test_malformed_gpu_lock_refused(repo):
    lock = repo / "experiments/real_s1/.retrain_v2_gpu.lock"
    lock.write_text("not-json", encoding="utf-8")
    req = LaunchRequest("2026-12-02_control_pw_auto_seed42", Path("experiments/runs"), "C0")
    v = validate_launch(req, repo_root=repo, pid_alive=lambda _p: False)
    assert not v.allowed
    assert any("GPU lock" in r for r in v.reasons)


def test_spawn_revalidates_preflight(repo):
    from ml.training import post_audit_campaign as pac

    req = LaunchRequest("2026-12-02_control_pw_auto_seed42", Path("experiments/runs"), "C0")
    bad = pac.LaunchVerdict(True, [])
    pf = json.loads((repo / "reports/post_audit_training/preflight_results.json").read_text())
    pf["all_required_passed"] = False
    (repo / "reports/post_audit_training/preflight_results.json").write_text(json.dumps(pf), encoding="utf-8")
    with pytest.raises(RuntimeError, match="revalidation"):
        pac.spawn_training(req, repo, data_root=repo, verdict=bad)