from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from app.core.config import settings
from app.core.logging import logger

connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    echo=False,
    future=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    future=True,
)

Base = declarative_base()


def get_db():
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_engine_url() -> str:
    """Return the configured DATABASE_URL (used by background job workers)."""
    return settings.DATABASE_URL


def schema_managed_by_alembic() -> bool:
    """Postgres production uses Alembic. Local SQLite and development still call create_all."""
    if settings.DATABASE_URL.startswith("sqlite"):
        return False
    return settings.ENVIRONMENT != "development"


def init_db():
    """Create database tables if they do not exist."""
    import app.models  # noqa: F401 - ensure models are imported

    if schema_managed_by_alembic():
        logger.info("Skipping create_all. Apply backend/migrations with Alembic before serving.")
        return
    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized successfully.")
