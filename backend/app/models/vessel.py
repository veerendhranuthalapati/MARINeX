from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Float, DateTime, JSON, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from app.core.database import Base


class Vessel(Base):
    __tablename__ = "vessels"

    id = Column(String, primary_key=True, index=True)
    mmsi = Column(Integer, unique=True, index=True, nullable=False)
    imo = Column(Integer, nullable=True, index=True)
    vessel_name = Column(String, nullable=False, index=True)
    vessel_type = Column(String, nullable=False)  # Tanker, Cargo, Tug, Fishing, etc.
    flag = Column(String, default="Unknown")
    callsign = Column(String, nullable=True)
    length_m = Column(Float, nullable=True)
    beam_m = Column(Float, nullable=True)
    draught_m = Column(Float, nullable=True)
    vessel_class = Column(String, nullable=True)
    gross_tonnage = Column(Float, nullable=True)
    deadweight_tonnage = Column(Float, nullable=True)
    year_built = Column(Integer, nullable=True)
    registry_source = Column(String, default="ais_self_reported")
    identity_confidence = Column(Float, default=0.5)
    metadata_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    ais_points = relationship("AISPoint", back_populates="vessel", cascade="all, delete-orphan")
    identities = relationship("VesselIdentityRecord", back_populates="vessel", cascade="all, delete-orphan")
    track_segments = relationship("VesselTrackSegment", back_populates="vessel", cascade="all, delete-orphan")
    candidacies = relationship("VesselCandidate", back_populates="vessel", cascade="all, delete-orphan")


class VesselIdentityRecord(Base):
    """Time-bounded vessel identity snapshots handling MMSI reuse and registry conflicts."""
    __tablename__ = "vessel_identities"

    id = Column(String, primary_key=True, index=True)
    vessel_id = Column(String, ForeignKey("vessels.id", ondelete="CASCADE"), nullable=False, index=True)
    mmsi = Column(Integer, nullable=False, index=True)
    imo = Column(Integer, nullable=True, index=True)
    vessel_name = Column(String, default="Unknown")
    callsign = Column(String, nullable=True)
    vessel_type = Column(String, default="Unknown")
    flag = Column(String, default="Unknown")
    data_source = Column(String, nullable=False, default="unknown")
    valid_from = Column(DateTime, nullable=True)
    valid_to = Column(DateTime, nullable=True)
    identity_confidence = Column(Float, default=0.5)
    conflicts_json = Column(JSON, default=list)
    registry_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    vessel = relationship("Vessel", back_populates="identities")


class AISPoint(Base):
    __tablename__ = "ais_points"

    id = Column(String, primary_key=True, index=True)
    vessel_id = Column(String, ForeignKey("vessels.id", ondelete="CASCADE"), nullable=False, index=True)
    mmsi = Column(Integer, nullable=True, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    speed = Column(Float, default=0.0)  # SOG in knots
    course = Column(Float, default=0.0)  # COG in degrees
    heading = Column(Float, default=0.0)  # True heading
    navigation_status = Column(String, default="Under way using engine")
    rot = Column(Float, nullable=True)
    position_accuracy = Column(Integer, nullable=True)
    raim_flag = Column(Boolean, nullable=True)
    msg_type = Column(Integer, nullable=True)
    source_provider = Column(String, default="unknown")
    original_record_id = Column(String, nullable=True)
    reception_timestamp = Column(DateTime, nullable=True)
    quality_flags = Column(JSON, default=list)

    vessel = relationship("Vessel", back_populates="ais_points")


class VesselTrackSegment(Base):
    __tablename__ = "vessel_track_segments"

    id = Column(String, primary_key=True, index=True)
    vessel_id = Column(String, ForeignKey("vessels.id", ondelete="CASCADE"), nullable=False, index=True)
    mmsi = Column(Integer, nullable=False, index=True)
    start_time = Column(DateTime, nullable=False, index=True)
    end_time = Column(DateTime, nullable=False, index=True)
    message_count = Column(Integer, default=0)
    interpolated_count = Column(Integer, default=0)
    duration_seconds = Column(Float, default=0.0)
    max_time_gap_seconds = Column(Float, default=0.0)
    mean_speed_knots = Column(Float, nullable=True)
    median_speed_knots = Column(Float, nullable=True)
    max_speed_knots = Column(Float, nullable=True)
    track_length_km = Column(Float, default=0.0)
    bounding_box = Column(JSON, nullable=True)
    quality_score = Column(Float, default=0.0)
    break_reason = Column(String, nullable=True)
    points_json = Column(JSON, default=list)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    vessel = relationship("Vessel", back_populates="track_segments")
