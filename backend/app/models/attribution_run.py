from datetime import datetime, timezone
from sqlalchemy import Column, String, DateTime, JSON
from app.core.database import Base


class AttributionRun(Base):
    """Versioned attribution execution ledger ensuring reproducibility."""
    __tablename__ = "attribution_runs"

    id = Column(String, primary_key=True, index=True)
    event_id = Column(String, nullable=False, index=True)
    slick_id = Column(String, nullable=True, index=True)
    algorithm_version = Column(String, nullable=False, default="attr_v2.0")
    config_hash = Column(String, nullable=False)
    ais_providers_used = Column(JSON, default=list)
    env_providers_used = Column(JSON, default=list)
    ais_query_start_utc = Column(DateTime, nullable=True)
    ais_query_end_utc = Column(DateTime, nullable=True)
    ais_query_bbox = Column(JSON, nullable=True)
    ais_coverage_status = Column(String, default="UNKNOWN")
    drift_status = Column(String, default="UNKNOWN")
    parameters = Column(JSON, default=dict)
    conclusion = Column(String, nullable=False, default="ABSTAINED")
    abstention_reason = Column(String, nullable=False, default="NONE")
    conclusion_detail = Column(String, default="")
    status = Column(String, default="COMPLETED")
    results_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
