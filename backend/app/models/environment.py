from datetime import datetime, timezone
from sqlalchemy import Column, String, Float, DateTime, JSON
from app.core.database import Base


class EnvironmentalSnapshot(Base):
    __tablename__ = "environmental_snapshots"

    id = Column(String, primary_key=True, index=True)
    slick_id = Column(String, nullable=True, index=True)
    timestamp = Column(DateTime, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    wind_speed = Column(Float, nullable=False)  # m/s
    wind_direction = Column(Float, nullable=False)  # deg
    ocean_current_u = Column(Float, nullable=False)  # m/s eastward
    ocean_current_v = Column(Float, nullable=False)  # m/s northward
    wave_height = Column(Float, default=1.0)  # meters
    source = Column(String, default="Copernicus Marine / ERA5")
    product_name = Column(String, nullable=True)
    spatial_resolution_deg = Column(Float, nullable=True)
    temporal_resolution_hours = Column(Float, nullable=True)
    uncertainty = Column(JSON, default=dict)
    quality_flags = Column(JSON, default=list)
    raw_data = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class EnvironmentalObservation(Base):
    """Historical met-ocean grid/point observation for time-varying drift modeling."""
    __tablename__ = "environmental_observations"

    id = Column(String, primary_key=True, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    grid_cell = Column(String, nullable=True)
    wind_u_mps = Column(Float, nullable=True)
    wind_v_mps = Column(Float, nullable=True)
    current_u_mps = Column(Float, nullable=True)
    current_v_mps = Column(Float, nullable=True)
    wave_height_m = Column(Float, nullable=True)
    stokes_u_mps = Column(Float, nullable=True)
    stokes_v_mps = Column(Float, nullable=True)
    provider = Column(String, nullable=False)
    product_name = Column(String, nullable=False)
    spatial_resolution_deg = Column(Float, nullable=True)
    uncertainty = Column(JSON, default=dict)
    quality_flags = Column(JSON, default=list)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
