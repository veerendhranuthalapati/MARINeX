"""Earthdata integration tests (no live credentials required for most cases)."""

from unittest.mock import patch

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
