"""Legacy synthetic workflows must never run or resurface for operational incidents."""

from app.models.incident import Incident


def test_demo_workflows_are_labeled_and_operational_access_is_blocked(client, db_session):
    seed = client.post("/api/v1/demo/seed")
    assert seed.status_code == 200
    slick_id = seed.json()["slick_id"]
    incident_id = seed.json()["incident_id"]

    drift = client.post(f"/api/v1/drift/{slick_id}/simulate", json={})
    assert drift.status_code == 200, drift.text
    assert drift.json()["parameters"]["data_provenance"] == "DEMO_DATA"
    attribution = client.post(f"/api/v1/attribution/{slick_id}/run", json={})
    assert attribution.status_code == 200, attribution.text
    assert attribution.json()["data_provenance"] == "DEMO_DATA"
    assert all(c["data_provenance"] == "DEMO_DATA" for c in attribution.json()["candidates"])
    from app.models.attribution import VesselCandidate
    old_count = len(client.get(f"/api/v1/candidates/{slick_id}").json())
    legacy = db_session.query(VesselCandidate).filter_by(slick_id=slick_id, run_id=None).first()
    db_session.add(VesselCandidate(id="fixture_v2_candidate", slick_id=slick_id, vessel_id=legacy.vessel_id,
        run_id="fixture_v2_run", proximity_score=1, temporal_score=1, trajectory_score=1,
        behavior_score=1, overall_score=1))
    db_session.commit()
    assert len(client.get(f"/api/v1/candidates/{slick_id}").json()) == old_count
    assert all(c["candidate_id"] != "fixture_v2_candidate" for c in client.get(f"/api/v1/incidents/{incident_id}/attribution").json())
    assert client.get(f"/api/v1/incidents/{incident_id}/origin").json()["status_label"] == "DEMO_DATA"
    report = client.post(f"/api/v1/reports/{slick_id}/generate", json={})
    assert report.status_code == 200
    assert report.json()["conclusion"] == "DEMO_ONLY"
    assert "DEMO ONLY" in report.json()["executive_summary"]
    evidence = client.get(f"/api/v1/incidents/{incident_id}/evidence").json()["evidence_records"]
    for kind in ("ENVIRONMENT", "DRIFT", "AIS", "CANDIDATE"):
        assert any(e["evidence_type"] == kind and e["status_label"] == "DEMO_DATA" for e in evidence)

    incident = db_session.query(Incident).filter_by(id=incident_id).one()
    incident.scenario = "OPERATIONAL"
    db_session.commit()
    assert client.post(f"/api/v1/drift/{slick_id}/simulate", json={}).status_code == 409
    assert client.get(f"/api/v1/drift/{slick_id}").status_code == 409
    assert client.post(f"/api/v1/attribution/{slick_id}/run", json={}).status_code == 409
    assert client.get(f"/api/v1/environment/{slick_id}").status_code == 409
    assert client.get(f"/api/v1/candidates/{slick_id}").json() == []
    assert client.get(f"/api/v1/incidents/{incident_id}/attribution").json() == []
    assert client.get(f"/api/v1/incidents/{incident_id}/drift-reports").json() == []
    assert client.get(f"/api/v1/incidents/{incident_id}/origin").status_code == 409
    assert client.post(f"/api/v1/reports/{slick_id}/generate", json={}).status_code == 409
    incident.scenario = "DEMO"
    db_session.commit()


def test_unbound_slick_is_not_assumed_to_be_demo(client, db_session):
    seed = client.post("/api/v1/demo/seed").json()
    from app.models.slick import OilSlick
    slick = db_session.query(OilSlick).filter_by(id=seed["slick_id"]).one()
    slick.incident_id = None
    db_session.commit()
    assert client.post(f"/api/v1/drift/{slick.id}/simulate", json={}).status_code == 409
    assert client.post(f"/api/v1/attribution/{slick.id}/run", json={}).status_code == 409
    slick.incident_id = seed["incident_id"]
    db_session.commit()
