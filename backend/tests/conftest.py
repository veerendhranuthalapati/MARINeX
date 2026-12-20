import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Ensure backend directory is in python sys.path
backend_path = Path(__file__).resolve().parent.parent
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

from app.core.database import Base, get_db
import app.models  # noqa: F401 - register all domain models
from app.main import app

# In-memory SQLite shared across the test session (avoids stale on-disk schema files).
SQLALCHEMY_TEST_DATABASE_URL = "sqlite://"

engine = create_engine(
    SQLALCHEMY_TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Create full schema once per pytest session."""
    import app.models  # noqa: F401 — ensure DriftSimulation and all tables register

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="function")
def db_session():
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(scope="function")
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def sample_slick_polygon():
    return [
        [71.385, 19.320],
        [71.402, 19.332],
        [71.425, 19.348],
        [71.450, 19.362],
        [71.462, 19.370],
        [71.458, 19.375],
        [71.438, 19.368],
        [71.415, 19.352],
        [71.392, 19.336],
        [71.380, 19.326],
        [71.385, 19.320],
    ]
