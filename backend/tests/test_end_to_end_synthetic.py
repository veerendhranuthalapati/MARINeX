"""
Deterministic SIH26143 synthetic scenario: vessels A (strong), B (weaker), C (incomplete).
"""

from datetime import datetime, timedelta, timezone

from app.schemas.ais import AISPointSchema, VesselSchema, VesselTrajectoryResponse
from app.services.attribution.engine import VesselAttributionEngine
from app.services.characterization.mask_analysis import characterize_binary_mask
from app.services.drift.service import MockDriftService
from app.services.environmental.csv_fixture_provider import CSVEnvironmentalProvider
from app.schemas.drift import DriftSimulationRequest
import numpy as np
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sih26143"


def _traj(mmsi: int, name: str, vtype: str, points):
    pts = []
    for lat, lon, mins_offset, sog in points:
        pts.append(
            AISPointSchema(
                vessel_id=f"vessel_{mmsi}",
                timestamp=datetime(2026, 3, 1, 5, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=mins_offset),
                latitude=lat,
                longitude=lon,
                speed=sog,
                course=90.0,
                heading=90.0,
                navigation_status="UnderWay",
            )
        )
    vessel = VesselSchema(
        id=f"vessel_{mmsi}",
        mmsi=mmsi,
        vessel_name=name,
        vessel_type=vtype,
        flag="SYN",
    )
    return VesselTrajectoryResponse(
        vessel=vessel,
        points=pts,
        point_count=len(pts),
        start_time=pts[0].timestamp,
        end_time=pts[-1].timestamp,
    )


def test_synthetic_vessel_ranking_abc():
    origin_lon, origin_lat = 71.420, 19.350
    origin_time = datetime(2026, 3, 1, 5, 0, 0, tzinfo=timezone.utc)
    origin_poly = [
        [origin_lon - 0.02, origin_lat - 0.02],
        [origin_lon + 0.02, origin_lat - 0.02],
        [origin_lon + 0.02, origin_lat + 0.02],
        [origin_lon - 0.02, origin_lat + 0.02],
        [origin_lon - 0.02, origin_lat - 0.02],
    ]

    vessel_a = _traj(
        900000001,
        "MV SYNTHETIC ALPHA DEMO",
        "Crude Oil Tanker",
        [
            (origin_lat, origin_lon - 0.02, -5, 10.0),
            (origin_lat, origin_lon, 0, 10.0),
            (origin_lat, origin_lon + 0.02, 5, 10.0),
        ],
    )
    vessel_b = _traj(
        900000002,
        "MV SYNTHETIC BETA DEMO",
        "Cargo Ship",
        [
            (origin_lat + 0.02, origin_lon + 0.03, 50, 12.0),
            (origin_lat + 0.015, origin_lon + 0.04, 60, 12.0),
            (origin_lat + 0.01, origin_lon + 0.05, 70, 12.0),
        ],
    )
    vessel_c = _traj(
        900000003,
        "MV SYNTHETIC GAMMA DEMO",
        "Supply Vessel",
        [(origin_lat - 0.01, origin_lon - 0.05, -120, 8.0)],
    )

    engine = VesselAttributionEngine()
    results = engine.evaluate_candidates(
        slick_id="synthetic_slick_001",
        origin_centroid=[origin_lon, origin_lat],
        origin_polygon_coords=origin_poly,
        origin_time=origin_time,
        trajectories=[vessel_b, vessel_c, vessel_a],
    )
    assert len(results.candidates) == 3
    top = results.candidates[0]
    assert top.vessel.mmsi == 900000001
    a_score = next(c for c in results.candidates if c.vessel.mmsi == 900000001).overall_score
    b_score = next(c for c in results.candidates if c.vessel.mmsi == 900000002).overall_score
    c_score = next(c for c in results.candidates if c.vessel.mmsi == 900000003).overall_score
    assert a_score > b_score
    assert c_score < a_score


def test_synthetic_mask_drift_environment_chain():
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[20:30, 15:35] = 1
    char = characterize_binary_mask(mask, pixel_spacing_m=10.0)
    assert char.connected_component_count == 1

    env = CSVEnvironmentalProvider(FIXTURES / "synthetic_environment.csv")
    snap = env.get_conditions(19.35, 71.42, datetime(2026, 3, 1, 6, 0, 0, tzinfo=timezone.utc))
    assert snap.ocean_current.u_component_mps == 0.25

    drift = MockDriftService()
    sim = drift.simulate(
        slick_id="syn",
        centroid=[71.42, 19.35],
        start_time=datetime(2026, 3, 1, 6, 0, 0, tzinfo=timezone.utc),
        req=DriftSimulationRequest(duration_hours=1.0, direction="FORECAST", time_step_seconds=600),
        wind_u=0.0,
        wind_v=0.0,
        current_u=snap.ocean_current.u_component_mps,
        current_v=snap.ocean_current.v_component_mps,
    )
    assert sim.status == "COMPLETED"
    assert sim.trajectory_geometry is not None
    assert len(sim.trajectory_geometry.get("coordinates", [])) >= 2