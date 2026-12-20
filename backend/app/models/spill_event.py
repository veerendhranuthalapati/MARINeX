from datetime import datetime, timezone
from sqlalchemy import Column, String, Float, DateTime, JSON, Boolean, ForeignKey
from app.core.database import Base


class SpillEvent(Base):
    """Persistent georeferenced oil-spill event with acquisition & age uncertainty."""
    __tablename__ = "spill_events"

    id = Column(String, primary_key=True, index=True)
    scene_id = Column(String, ForeignKey("satellite_scenes.id", ondelete="SET NULL"), nullable=True, index=True)
    slick_id = Column(String, ForeignKey("oil_slicks.id", ondelete="SET NULL"), nullable=True, index=True)
    incident_id = Column(String, ForeignKey("incidents.id", ondelete="SET NULL"), nullable=True, index=True)
    source_record = Column(String, nullable=True)
    source_product = Column(String, nullable=True)
    model_run_id = Column(String, nullable=True)
    detection_timestamp = Column(DateTime, nullable=True)
    acquisition_start_utc = Column(DateTime, nullable=True)
    acquisition_end_utc = Column(DateTime, nullable=True)
    acquisition_center_utc = Column(DateTime, nullable=True)
    review_status = Column(String, default="UNREVIEWED")
    event_validation_tier = Column(String, default="UNVERIFIED_MODEL_DETECTION", index=True)
    event_confidence = Column(Float, default=0.0)
    event_type = Column(String, default="SUSPECTED_OIL_SPILL")
    crs = Column(String, nullable=True)
    georeferenced = Column(Boolean, default=False)
    geometry_geojson = Column(JSON, nullable=True)
    pixel_geometry = Column(JSON, nullable=True)
    centroid = Column(JSON, nullable=True)
    area_km2 = Column(Float, nullable=True)
    acquisition_meta = Column(JSON, default=dict)
    detection_uncertainty = Column(JSON, default=dict)
    age_hypotheses = Column(JSON, default=list)
    provenance = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
