"""Production API calls require a bearer token. Development does not."""

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.database import schema_managed_by_alembic
from app.main import app


def test_development_health_stays_open(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_production_rejects_missing_bearer(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "MARINEX_API_TOKEN", "unit-test-token")
    with TestClient(app) as client:
        open_health = client.get("/api/v1/health")
        denied = client.get("/api/v1/incidents")
        allowed = client.get(
            "/api/v1/incidents",
            headers={"Authorization": "Bearer unit-test-token"},
        )
    assert open_health.status_code == 200
    assert denied.status_code == 401
    assert allowed.status_code != 401


def test_postgres_production_skips_create_all(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "DATABASE_URL", "postgresql+psycopg2://db/marinex")
    assert schema_managed_by_alembic() is True


def test_sqlite_development_keeps_create_all(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "DATABASE_URL", "sqlite:///./marinex.db")
    assert schema_managed_by_alembic() is False
