def test_pipeline_health(client):
    r = client.get("/api/v1/pipeline/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_pipeline_requires_explicit_demo_environment(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.pipeline.orchestrator import IncidentPipelineOrchestrator
    from app.repositories.slick_repo import SlickRepository
    from app.repositories.scene_repo import SceneRepository

    slick = SimpleNamespace(scene_id="scene", geometry={"coordinates": [[[71, 19], [71.1, 19], [71.1, 19.1], [71, 19]]]}, confidence=0.8, detected_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    scene = SimpleNamespace(latitude=19, longitude=71)
    monkeypatch.setattr(SlickRepository, "get_by_id", lambda db, sid: slick)
    monkeypatch.setattr(SceneRepository, "get_by_id", lambda db, sid: scene)
    service = IncidentPipelineOrchestrator()
    result = service.run_post_detection(None, incident_id="incident", slick_id="slick")
    steps = {s.step: s for s in result.steps}
    assert steps["environment"].status == "SKIPPED"
    assert steps["drift"].status == "SKIPPED"
    assert steps["attribution"].status == "SKIPPED"
    assert "environment" not in result.artifacts
    demo = service.run_post_detection(None, incident_id="incident", slick_id="slick", allow_demo_environment=True)
    assert demo.artifacts["environment"]["raw_data"]["quality"] == "DEMO_FALLBACK"
    assert next(s for s in demo.steps if s.step == "environment").status == "DEMO"
