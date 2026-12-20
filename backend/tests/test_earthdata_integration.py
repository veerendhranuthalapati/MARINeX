"""Earthdata integration tests (no live credentials required for most cases)."""

from unittest.mock import patch
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


def test_earthdata_sources_list(client: TestClient):
    r = client.get("/api/v1/earthdata/sources?probe=true")
    assert r.status_code == 200
    body = r.json()
    assert "sources" in body
    ids = {s["source_id"] for s in body["sources"]}
    assert "asf_search" in ids
    assert "gibs" in ids
    assert "giovanni" in ids


def test_earthdata_auth_status(client: TestClient):
    r = client.get("/api/v1/earthdata/auth/status")
    assert r.status_code == 200
    assert r.json()["auth_configured"] in (True, False)


@patch("app.services.external_data.asf_service.search_sentinel1")
def test_asf_search_endpoint(mock_search, client: TestClient):
    mock_search.return_value = {"count": 1, "results": [{"granule_name": "TEST_GRANULE"}]}
    r = client.post(
        "/api/v1/earthdata/asf/search",
        json={
            "bbox": {"west": 71, "south": 19, "east": 72, "north": 20},
            "start": "2024-01-01",
            "end": "2024-01-07",
        },
    )
    assert r.status_code == 200
    assert r.json()["count"] == 1


def test_asf_returns_product_geometry_and_includes_end_day(client: TestClient, monkeypatch):
    import asf_search
    geometry = {"type": "Polygon", "coordinates": [[[71, 19], [72, 19], [72, 20], [71, 19]]]}
    product = SimpleNamespace(properties={"sceneName": "TEST_GRANULE", "startTime": "2024-01-14T12:00:00Z"}, geometry=geometry)
    observed = {}
    def fake_search(**kwargs):
        observed.update(kwargs)
        return [product]
    monkeypatch.setattr(asf_search, "search", fake_search)
    response = client.post("/api/v1/earthdata/asf/search", json={
        "bbox": {"west": 71, "south": 19, "east": 72, "north": 20},
        "start": "2024-01-01", "end": "2024-01-14", "max_results": 1,
    })
    assert response.status_code == 200
    assert response.json()["results"][0]["footprint_geojson"] == geometry
    assert observed["end"] == "2024-01-14T23:59:59.999999Z"


@pytest.mark.parametrize("bbox,start,end", [
    ({"west": 72, "south": 19, "east": 71, "north": 20}, "2024-01-01", "2024-01-14"),
    ({"west": 71, "south": -91, "east": 72, "north": 20}, "2024-01-01", "2024-01-14"),
    ({"west": 71, "south": 19, "east": 72, "north": 20}, "2024-02-01", "2024-01-14"),
    ({"west": 71, "south": 19, "east": 72, "north": 20}, "not-a-date", "2024-01-14"),
])
def test_asf_rejects_invalid_search_without_calling_provider(client, bbox, start, end):
    with patch("app.services.external_data.asf_service.search_sentinel1") as search:
        response = client.post("/api/v1/earthdata/asf/search", json={"bbox": bbox, "start": start, "end": end})
    assert response.status_code == 422
    search.assert_not_called()


def test_asf_provider_failure_is_structured(client):
    with patch("app.services.external_data.asf_service.search_sentinel1", side_effect=ConnectionError("private debug details")):
        response = client.post("/api/v1/earthdata/asf/search", json={
            "bbox": {"west": 71, "south": 19, "east": 72, "north": 20},
            "start": "2024-01-01", "end": "2024-01-14",
        })
    assert response.status_code == 502
    assert "private debug details" not in response.text


def test_hyp3_compatibility_endpoint(client: TestClient):
    r = client.get("/api/v1/earthdata/compatibility/hyp3")
    assert r.status_code == 200
    assert r.json()["status"] == "NOT_VERIFIED_FOR_PRODUCTION_ML"


def test_asf_live_probe():
    pytest.importorskip("asf_search")
    from app.services.external_data.asf_service import probe_asf_search

    assert probe_asf_search() >= 0


def test_gibs_layers(client: TestClient):
    r = client.get("/api/v1/earthdata/gibs/layers")
    assert r.status_code == 200
    layers = r.json()
    assert isinstance(layers, list)
