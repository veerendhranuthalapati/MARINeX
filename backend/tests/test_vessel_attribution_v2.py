"""
Comprehensive test suite for MARINeX Vessel Identification, AIS Trajectory Analysis,
Geospatial Spill Events, Multi-Hypothesis Drift, and 7-Factor Attribution + Abstention.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest
import tifffile

from app.schemas.attribution_contracts import (
    AISObservationContract,
    AbstentionReason,
    EventValidationTier,
)
from app.services.ais.gfw_provider import GFWAISProvider
from app.services.ais.identity import resolve_vessel_identities
from app.services.ais.track_reconstruction import VesselTrackService
from app.services.attribution.investigation_service import AttributionInvestigationService
from app.services.attribution.ranking import VesselRankingService
from app.services.attribution.sar_vessel_service import SarVesselService
from app.services.ais.composite_provider import CompositeAISProvider
from app.services.ais.provider import AISProvider
from app.services.drift.service import LagrangianEnsembleDriftEngine
from app.services.environmental.csv_fixture_provider import CSVEnvironmentalProvider
from app.services.geospatial.georef import extract_geotiff_transform, mask_to_polygons
from app.services.spill_event.service import SpillEventService
from app.utils.geo import haversine_km, point_to_polygon_distance_km, trajectory_intersects_polygon
from app.schemas.ais import AISPointSchema, VesselSchema, VesselTrajectoryResponse


class _InMemoryAISProvider(AISProvider):
    def __init__(self, observations, vessels):
        self._obs = observations
        self._vessels = vessels

    def query_vessels(self, bounding_box, start_time, end_time, vessel_types=None):
        return list(self._vessels.values())

    def get_vessel_trajectory(self, vessel_id, start_time=None, end_time=None):
        return None

    def get_all_trajectories_in_window(self, bounding_box, start_time, end_time):
        return []

    def get_positions(self, bounding_box, start_time, end_time, limit=1000, offset=0):
        return self._obs[offset : offset + limit]


def _make_geotiff(path: Path, arr: np.ndarray, lon0: float = 71.2, lat0: float = 19.3, scale: float = 0.0001):
    # Write WGS84 GeoTIFF tags (GeoKeyDirectoryTag + ModelPixelScaleTag + ModelTiepointTag)
    extratags = [
        (33550, "d", 3, (scale, scale, 0.0), False),
        (33922, "d", 6, (0.0, 0.0, 0.0, lon0, lat0, 0.0), False),
        (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), False),
    ]
    tifffile.imwrite(str(path), arr, extratags=extratags)


# ---------------------------------------------------------------------------
# 1. Spill Event & Georeferencing Tests
# ---------------------------------------------------------------------------

def test_geotiff_affine_and_mask_to_wgs84_polygons(tmp_path: Path):
    tif = tmp_path / "test_s1.tif"
    img = np.zeros((100, 100, 2), dtype=np.float32)
    _make_geotiff(tif, img, lon0=71.2, lat0=19.4, scale=0.0002)

    gt = extract_geotiff_transform(tif)
    assert gt.georeferenced is True
    assert gt.crs == "EPSG:4326"
    assert gt.pixel_spacing_m is not None and gt.pixel_spacing_m > 10.0

    # Two disconnected blobs -> MultiPolygon
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:25, 10:25] = 1
    mask[60:75, 60:75] = 1
    probs = np.full((100, 100), 0.85, dtype=np.float32)

    evt = SpillEventService.build_from_geotiff_mask(
        event_id="evt_geo_1",
        tif_path=tif,
        binary_mask=mask,
        prob_map=probs,
        acquisition_time_utc=datetime(2026, 3, 1, 6, 0, tzinfo=timezone.utc),
        validation_tier=EventValidationTier.HUMAN_REVIEWED_DETECTION,
    )
    assert evt.acquisition.georeferenced is True
    assert evt.geometry.fragment_count == 2
    assert evt.geometry.geometry_geojson["type"] == "MultiPolygon"
    assert evt.geometry.pixel_geometry is not None
    assert evt.geometry.area_km2 is not None and evt.geometry.area_km2 > 0
    assert evt.detection_uncertainty.mean_score == pytest.approx(0.85, rel=1e-2)


def test_projected_geotiff_prefers_projected_crs(tmp_path: Path):
    tif = tmp_path / "projected.tif"
    tags = [(33550, "d", 3, (10., 10., 0.), False),
            (33922, "d", 6, (0., 0., 0., 500000., 2000000., 0.), False),
            (34735, "H", 20, (1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 2048, 0, 1, 4326, 3072, 0, 1, 32631), False)]
    tifffile.imwrite(str(tif), np.zeros((10, 10), dtype=np.uint8), extratags=tags)
    info = extract_geotiff_transform(tif)
    assert info.georeferenced and info.crs == "EPSG:32631"
    assert info.pixel_spacing_m == 10


def test_mask_polygon_preserves_holes_and_pixel_area():
    from shapely.geometry import shape
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:18, 2:18] = 1
    mask[7:11, 7:11] = 0
    result = mask_to_polygons(mask, affine=[0.001, 0, 71, 0, -0.001, 19], crs="EPSG:4326")
    pixel = shape(result["pixel_geometry"])
    geo = shape(result["geometry_geojson"])
    assert len(pixel.interiors) == len(geo.interiors) == 1
    assert pixel.area == int(mask.sum())
    filled = mask_to_polygons(np.ones((16, 16), dtype=np.uint8), affine=[0.001, 0, 71, 0, -0.001, 19], crs="EPSG:4326")
    assert result["area_km2"] < filled["area_km2"]


def test_empty_mask_and_ungeoreferenced_tiff(tmp_path: Path):
    plain_tif = tmp_path / "plain.tif"
    tifffile.imwrite(str(plain_tif), np.zeros((64, 64), dtype=np.float32))
    empty_mask = np.zeros((64, 64), dtype=np.uint8)

    evt = SpillEventService.build_from_geotiff_mask(
        event_id="evt_ungeo",
        tif_path=plain_tif,
        binary_mask=empty_mask,
        acquisition_time_utc=None,
    )
    assert evt.acquisition.georeferenced is False
    assert evt.geometry.geometry_geojson is None
    assert evt.geometry.fragment_count == 0
    assert SpillEventService.build_search_window(evt) is None


# ---------------------------------------------------------------------------
# 2. AIS Quality, Identity Resolution & Track Reconstruction Tests
# ---------------------------------------------------------------------------

def test_ais_preprocess_flags_duplicates_jumps_and_preserves_originals():
    t0 = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    obs = [
        AISObservationContract(mmsi=419000111, latitude=19.10, longitude=71.10, timestamp_utc=t0 + timedelta(minutes=15), sog_knots=10.0, cog_degrees=90.0),
        AISObservationContract(mmsi=419000111, latitude=19.10, longitude=71.10, timestamp_utc=t0, sog_knots=10.0, cog_degrees=90.0),  # out-of-order
        AISObservationContract(mmsi=419000111, latitude=19.10, longitude=71.10, timestamp_utc=t0, sog_knots=10.0, cog_degrees=90.0),  # duplicate
        AISObservationContract(mmsi=419000111, latitude=45.0, longitude=10.0, timestamp_utc=t0 + timedelta(minutes=20), sog_knots=10.0),  # impossible jump
        AISObservationContract(mmsi=419000111, latitude=95.0, longitude=71.10, timestamp_utc=t0 + timedelta(minutes=25), sog_knots=10.0),  # invalid lat
    ]
    svc = VesselTrackService(max_gap_minutes=60.0, max_interp_gap_minutes=30.0)
    track = svc.reconstruct("v1", 419000111, obs)

    assert len(track.raw_observations) == 5  # originals preserved
    assert track.coverage_metrics["usable_count"] == 2
    flags = {f for o in track.flagged_observations for f in o.quality_flags}
    assert "duplicate_timestamp" in flags
    assert "impossible_position_jump" in flags
    assert "invalid_coordinate" in flags


def test_track_segmentation_and_conservative_interpolation_limits():
    t0 = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    obs = [
        AISObservationContract(mmsi=419000222, latitude=19.00, longitude=71.00, timestamp_utc=t0, sog_knots=12.0, cog_degrees=45.0),
        # 25-min gap -> within max_interp_gap_minutes (30m) -> should interpolate 1 point @ 10m & 20m
        AISObservationContract(mmsi=419000222, latitude=19.05, longitude=71.05, timestamp_utc=t0 + timedelta(minutes=25), sog_knots=12.0, cog_degrees=45.0),
        # 90-min gap -> exceeds max_gap_minutes (60m) -> MUST split segment & NOT interpolate across gap
        AISObservationContract(mmsi=419000222, latitude=19.20, longitude=71.20, timestamp_utc=t0 + timedelta(minutes=115), sog_knots=12.0, cog_degrees=45.0),
    ]
    svc = VesselTrackService(max_gap_minutes=60.0, max_interp_gap_minutes=30.0, interp_step_minutes=10.0)
    track = svc.reconstruct("v2", 419000222, obs)

    assert len(track.segments) == 2
    assert track.segments[0].interpolated_count == 2
    assert all(p.is_interpolated and p.position_uncertainty_m > 50.0 for p in track.segments[0].points if p.interpolation_method)
    # Segment 2 starts at t0+115m; no points between t0+25m and t0+115m
    assert track.segments[1].start_time_utc == t0 + timedelta(minutes=115)


def test_identity_resolution_detects_mmsi_reuse_and_imo_conflict():
    t0 = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    obs = [
        AISObservationContract(mmsi=555000111, imo=9111111, vessel_name="VESSEL ALPHA", latitude=19.0, longitude=71.0, timestamp_utc=t0),
        AISObservationContract(mmsi=555000111, imo=9222222, vessel_name="VESSEL BETA", latitude=19.1, longitude=71.1, timestamp_utc=t0 + timedelta(hours=2)),
    ]
    idents, _ = resolve_vessel_identities(obs)
    assert len(idents) == 2
    assert all(i.identity_conflicts for i in idents.values())


def test_gfw_provider_handles_vessels_events_sar_and_403_tracks():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/vessels/search":
            return httpx.Response(200, json={
                "entries": [{
                    "selfReportedInfo": [{"id": "gfw-uuid-1", "ssvid": "419000379", "imo": "9473200", "shipname": "AB 3000"}],
                    "registryInfo": [{"id": "gfw-uuid-1", "ssvid": "419000379", "imo": "9473200", "shipname": "AB 3000", "flag": "IND", "geartype": "TANKER"}],
                    "combinedSourcesInfo": [],
                }]
            })
        if request.url.path == "/v3/events":
            return httpx.Response(200, json={
                "entries": [{"id": "ev1", "type": "gap", "vessel": {"id": "gfw-uuid-1", "ssvid": "419000379", "name": "AB 3000", "flag": "IND", "type": "TANKER"}}]
            })
        if request.url.path == "/v3/4wings/report":
            return httpx.Response(200, json={
                "entries": [{"public-global-sar-presence:v5.0": [{"mmsi": "419000379", "shipName": "AB 3000", "detections": 1, "entryTimestamp": "2026-03-01T06:00:00Z"}]}]
            })
        if "/tracks" in request.url.path:
            return httpx.Response(403, json={"error": "Forbidden"})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    gfw = GFWAISProvider(token="dummy_test_token", client=client, rate_limit_rps=100.0)

    ident = gfw.get_vessel_static_data("419000379")
    assert ident is not None and ident.imo == 9473200 and ident.flag == "IND"
    evs = gfw.get_vessel_events(start_time=datetime(2026, 3, 1, tzinfo=timezone.utc), end_time=datetime(2026, 3, 2, tzinfo=timezone.utc))
    assert len(evs) == 1
    sar = gfw.get_sar_vessel_detections([71.0, 19.0, 72.0, 20.0], datetime(2026, 3, 1, tzinfo=timezone.utc), datetime(2026, 3, 2, tzinfo=timezone.utc))
    assert len(sar) == 1 and sar[0]["mmsi"] == "419000379"
    # 403 tracks -> returns None and sets honest restriction status (never fabricates tracks)
    assert gfw.get_vessel_trajectory("419000379") is None
    assert "RESTRICTED" in gfw.tracks_access_status


# ---------------------------------------------------------------------------
# 3. Geospatial & Drift Ensemble Tests
# ---------------------------------------------------------------------------

def test_geodesic_point_to_polygon_edge_and_intersection():
    poly = [[71.0, 19.0], [71.1, 19.0], [71.1, 19.1], [71.0, 19.1], [71.0, 19.0]]
    assert point_to_polygon_distance_km(19.05, 71.05, poly) == 0.0
    # Point at midpoint east edge (19.05, 71.2) -> closest to edge (71.1, 19.05), ~10.5 km
    d = point_to_polygon_distance_km(19.05, 71.2, poly)
    assert 9.5 < d < 11.5
    assert trajectory_intersects_polygon([(70.9, 19.05), (71.2, 19.05)], poly) is True


def test_ensemble_drift_constant_zero_and_reproducibility():
    engine = LagrangianEnsembleDriftEngine(forcing_uncertainty_mps=0.0, default_diffusion=0.5, seed=42)
    t_acq = datetime(2026, 3, 1, 6, 0, tzinfo=timezone.utc)

    # Zero current & wind -> negligible displacement
    zero = engine.simulate_ensemble(
        slick_id="s_zero",
        seed_points=[[71.3, 19.25]],
        start_time=t_acq,
        duration_hours=4.0,
        direction="HINDCAST",
        forcing_fn=lambda _lo, _la, _t: (0.0, 0.0, 0.0, 0.0),
    )
    assert zero["uncertainty"]["drift_distance_km"] < 0.5

    # Eastward current 1.0 m/s -> 4h hindcast moves centroid WEST (~14.4 km)
    east1 = engine.simulate_ensemble(
        slick_id="s_east",
        seed_points=[[71.3, 19.25]],
        start_time=t_acq,
        duration_hours=4.0,
        direction="HINDCAST",
        forcing_fn=lambda _lo, _la, _t: (0.0, 0.0, 1.0, 0.0),
    )
    east2 = engine.simulate_ensemble(
        slick_id="s_east",
        seed_points=[[71.3, 19.25]],
        start_time=t_acq,
        duration_hours=4.0,
        direction="HINDCAST",
        forcing_fn=lambda _lo, _la, _t: (0.0, 0.0, 1.0, 0.0),
    )
    assert east1["probable_centroid"] == east2["probable_centroid"]  # fixed-seed deterministic
    assert east1["probable_centroid"][0] < 71.20
    assert 13.0 < east1["uncertainty"]["drift_distance_km"] < 16.0


# ---------------------------------------------------------------------------
# 4. End-to-End Attribution, Multi-Age Matching & Abstention Tests
# ---------------------------------------------------------------------------

def _build_synthetic_geolocated_event(
    *,
    t_acq: datetime,
    tier: EventValidationTier = EventValidationTier.HUMAN_REVIEWED_DETECTION,
    georeferenced: bool = True,
    acq_time: bool = True,
):
    from types import SimpleNamespace

    slick = SimpleNamespace(
        id="slick_attr_test",
        scene_id="scene_attr_test",
        geometry={"type": "Polygon", "coordinates": [[[71.39, 19.24], [71.41, 19.24], [71.41, 19.26], [71.39, 19.26], [71.39, 19.24]]]},
        centroid=[71.40, 19.25],
        area_km2=4.5,
        perimeter_km=8.5,
        compactness=0.78,
        length_km=2.5,
        width_km=1.8,
        orientation_deg=45.0,
        confidence=0.88,
        detection_method="TEST_FIXTURE",
        detected_at=t_acq,
        attributes={"fragment_count": 1},
    )
    scene = SimpleNamespace(
        id="scene_attr_test",
        source="Sentinel-1A",
        sensor="C-SAR",
        acquisition_time=t_acq if acq_time else None,
        resolution=10.0,
        metadata_json={"georeferenced": georeferenced, "crs": "EPSG:4326" if georeferenced else None, "human_validated": tier == EventValidationTier.HUMAN_REVIEWED_DETECTION},
    )
    evt = SpillEventService.build_from_slick_and_scene(
        slick=slick, scene=scene, validation_tier=tier, age_hours=[4.0]
    )
    if not acq_time:
        evt.acquisition.acquisition_center_utc = None
        evt.detection_timestamp_utc = None
    return evt


def test_attribution_prefers_drift_origin_vessel_over_nearest_at_acquisition(tmp_path: Path):
    # Slick observed at [71.40, 19.25] at 06:00 UTC.
    # Eastward current 1.0 m/s -> 4h hindcast origin is ~14.4 km WEST (~[71.26, 19.25]) at 02:00 UTC!
    t_acq = datetime(2026, 3, 1, 6, 0, tzinfo=timezone.utc)
    env_csv = tmp_path / "env.csv"
    env_csv.write_text(
        "timestamp_utc,latitude,longitude,current_u_ms,current_v_ms,wind_u_ms,wind_v_ms\n"
        "2026-03-01T00:00:00Z,19.25,71.30,1.0,0.0,0.0,0.0\n"
        "2026-03-01T06:00:00Z,19.25,71.30,1.0,0.0,0.0,0.0\n",
        encoding="utf-8",
    )
    env_prov = CSVEnvironmentalProvider(env_csv)

    # Vessel A (true source): passed [71.26, 19.25] at 02:00 UTC, then sailed away east to 71.80 by 06:00 UTC
    # Vessel B (red herring): sailed right past observed slick [71.40, 19.25] at 05:50 UTC (3h50m AFTER release!)
    obs = [
        AISObservationContract(mmsi=111111111, imo=9111111, vessel_name="TRUE ORIGIN TANKER", latitude=19.25, longitude=71.20, timestamp_utc=t_acq - timedelta(hours=4, minutes=30), sog_knots=10.0, cog_degrees=90.0),
        AISObservationContract(mmsi=111111111, imo=9111111, vessel_name="TRUE ORIGIN TANKER", latitude=19.25, longitude=71.26, timestamp_utc=t_acq - timedelta(hours=4), sog_knots=10.0, cog_degrees=90.0),
        AISObservationContract(mmsi=111111111, imo=9111111, vessel_name="TRUE ORIGIN TANKER", latitude=19.25, longitude=71.33, timestamp_utc=t_acq - timedelta(hours=3, minutes=30), sog_knots=10.0, cog_degrees=90.0),
        AISObservationContract(mmsi=111111111, imo=9111111, vessel_name="TRUE ORIGIN TANKER", latitude=19.25, longitude=71.80, timestamp_utc=t_acq, sog_knots=12.0, cog_degrees=90.0),

        AISObservationContract(mmsi=222222222, imo=9222222, vessel_name="LATE PASSERBY", latitude=19.25, longitude=71.39, timestamp_utc=t_acq - timedelta(minutes=20), sog_knots=14.0, cog_degrees=90.0),
        AISObservationContract(mmsi=222222222, imo=9222222, vessel_name="LATE PASSERBY", latitude=19.25, longitude=71.41, timestamp_utc=t_acq, sog_knots=14.0, cog_degrees=90.0),
    ]
    comp = CompositeAISProvider(primary_track_provider=_InMemoryAISProvider(obs, {}))
    evt = _build_synthetic_geolocated_event(t_acq=t_acq)

    svc = AttributionInvestigationService(ais_provider=comp)
    res = svc.run_for_event(event=evt, allow_demo_env_fallback=False, env_provider=env_prov, persist=False)
    run = res["run"]

    assert run.conclusion == "CANDIDATE_IDENTIFIED"
    assert len(run.candidates) == 2
    assert run.candidates[0].mmsi == 111111111
    assert run.candidates[0].ranking_score > run.candidates[1].ranking_score
    assert run.candidates[0].positive_evidence
    assert run.candidates[1].contradictory_evidence  # temporally/spatially incompatible with 02:00 origin


def test_abstention_gates_unverified_ungeoref_no_ais_and_missing_env(tmp_path: Path):
    t_acq = datetime(2026, 3, 1, 6, 0, tzinfo=timezone.utc)
    comp_empty = CompositeAISProvider(primary_track_provider=None, gfw_provider=None)
    svc = AttributionInvestigationService(ais_provider=comp_empty)

    # 1. Unverified upstream B0 detection -> ABSTAINED
    evt_unver = _build_synthetic_geolocated_event(t_acq=t_acq, tier=EventValidationTier.UNVERIFIED_MODEL_DETECTION)
    r1 = svc.run_for_event(event=evt_unver, persist=False)["run"]
    assert r1.conclusion == "ABSTAINED"
    assert r1.abstention_reason == AbstentionReason.UNVERIFIED_UPSTREAM_DETECTION

    # 2. Missing georeferencing -> ABSTAINED
    evt_ungeo = _build_synthetic_geolocated_event(t_acq=t_acq, georeferenced=False)
    r2 = svc.run_for_event(event=evt_ungeo, persist=False)["run"]
    assert r2.conclusion == "ABSTAINED"
    assert r2.abstention_reason == AbstentionReason.MISSING_GEOREFERENCING

    # 3. Missing acquisition time -> ABSTAINED
    evt_notime = _build_synthetic_geolocated_event(t_acq=t_acq, acq_time=False)
    r3 = svc.run_for_event(event=evt_notime, persist=False)["run"]
    assert r3.conclusion == "ABSTAINED"
    assert r3.abstention_reason == AbstentionReason.MISSING_ACQUISITION_TIME

    # 4. No AIS coverage -> ABSTAINED
    evt_ok = _build_synthetic_geolocated_event(t_acq=t_acq)
    r4 = svc.run_for_event(event=evt_ok, allow_demo_env_fallback=False, persist=False)["run"]
    assert r4.conclusion == "ABSTAINED"
    assert r4.abstention_reason == AbstentionReason.NO_AIS_COVERAGE

    # 5. Missing environmental data (allow_demo_env_fallback=False) -> drift_status == DRIFT_UNAVAILABLE
    obs = [AISObservationContract(mmsi=333333333, latitude=19.25, longitude=71.40, timestamp_utc=t_acq - timedelta(minutes=30), sog_knots=10.0)]
    comp_obs = CompositeAISProvider(primary_track_provider=_InMemoryAISProvider(obs, {}))
    svc_no_env = AttributionInvestigationService(ais_provider=comp_obs)
    empty_env = CSVEnvironmentalProvider(tmp_path / "does_not_exist.csv")
    r5 = svc_no_env.run_for_event(event=evt_ok, allow_demo_env_fallback=False, env_provider=empty_env, persist=False)["run"]
    assert r5.drift_status == "DRIFT_UNAVAILABLE"
    assert any("drift modeling unavailable" in m.lower() for c in r5.candidates for m in c.missing_evidence)


@pytest.mark.parametrize("missing", ["georeferencing", "acquisition_time"])
def test_early_abstention_is_serialized_by_api(client, monkeypatch, missing):
    seed = client.post("/api/v1/demo/seed")
    slick_id = seed.json().get("slick_id") or "slick_scene_s1a_2026_001"
    event = _build_synthetic_geolocated_event(t_acq=datetime(2026, 3, 1, tzinfo=timezone.utc), georeferenced=missing != "georeferencing", acq_time=missing != "acquisition_time")
    monkeypatch.setattr(SpillEventService, "build_from_slick_and_scene", lambda **kwargs: event)
    response = client.post(f"/api/v1/attribution/v2/{slick_id}/run", json={})
    assert response.status_code == 200
    assert response.json()["run"]["conclusion"] == "ABSTAINED"
    assert response.json()["gfw_events"] == []
    assert response.json()["search_window"] is None
    latest = client.get(f"/api/v1/attribution/v2/{event.slick_id}/latest")
    assert latest.status_code == 200
    assert latest.json()["run_id"] == response.json()["run"]["run_id"]
    assert latest.json()["conclusion"] == "ABSTAINED"
    assert latest.json()["candidates"] == []


def test_synthetic_forcing_and_incomplete_ais_force_abstention():
    event = _build_synthetic_geolocated_event(t_acq=datetime(2026, 3, 1, tzinfo=timezone.utc))
    ranking = VesselRankingService()
    common = dict(event=event, matched_candidates={}, ais_providers_used=[], search_window=None, drift_available=True)
    demo = ranking.score_and_rank(**common, ais_coverage_status="TRACKS_AVAILABLE", env_providers_used=["DEMO_SYNTHETIC_BASELINE"])
    assert demo.conclusion == "ABSTAINED" and demo.abstention_reason == AbstentionReason.DRIFT_UNAVAILABLE
    incomplete = ranking.score_and_rank(**common, ais_coverage_status="AIS_TRACKS_INCOMPLETE", env_providers_used=[])
    assert incomplete.conclusion == "ABSTAINED" and incomplete.abstention_reason == AbstentionReason.NO_AIS_COVERAGE


def test_composite_ais_reads_past_first_page():
    t = datetime(2026, 3, 1, tzinfo=timezone.utc)
    first = AISObservationContract(mmsi=111111111, latitude=19, longitude=71, timestamp_utc=t)
    last = AISObservationContract(mmsi=222222222, latitude=19, longitude=71, timestamp_utc=t)
    provider = _InMemoryAISProvider([first] * 50000 + [last], {})
    bundle = CompositeAISProvider(primary_track_provider=provider).collect_window_bundle([70, 18, 72, 20], t, t)
    assert len(bundle["observations"]) == 50001
    assert bundle["observations"][-1].mmsi == 222222222
    assert bundle["coverage_status"] == "TRACKS_AVAILABLE"
    assert bundle["observations_complete"] and bundle["observation_count"] == 50001


def test_composite_ais_rejects_repeated_page():
    t = datetime(2026, 3, 1, tzinfo=timezone.utc)
    obs = AISObservationContract(mmsi=111111111, latitude=19, longitude=71, timestamp_utc=t)
    class RepeatingProvider(_InMemoryAISProvider):
        def get_positions(self, bounding_box, start_time, end_time, limit=1000, offset=0):
            return [obs] * limit
    bundle = CompositeAISProvider(primary_track_provider=RepeatingProvider([], {})).collect_window_bundle([70, 18, 72, 20], t, t)
    assert bundle["coverage_status"] == "AIS_TRACKS_INCOMPLETE"
    assert bundle["observations_complete"] is False


def test_attribution_v2_api_endpoints_and_review_flow(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "GFW_API_TOKEN", "")
    monkeypatch.setattr(settings, "NASA_OSCAR_ENABLED", False)
    monkeypatch.setattr(settings, "NASA_HARMONY_ENABLED", False)

    seed = client.post("/api/v1/demo/seed")
    assert seed.status_code == 200
    slick_id = seed.json().get("slick_id") or "slick_scene_s1a_2026_001"

    # Check AIS coverage & paginated positions endpoints
    cov = client.get("/api/v1/ais/coverage")
    assert cov.status_code == 200
    assert "local_provider" in cov.json()

    pos = client.get("/api/v1/ais/positions?limit=5&offset=0")
    assert pos.status_code == 200
    assert pos.json()["count"] <= 5

    # Run Attribution V2 on seeded demo slick
    res = client.post(f"/api/v1/attribution/v2/{slick_id}/run", json={"age_hours": [2.0, 4.0]})
    assert res.status_code == 200
    body = res.json()
    assert "run" in body and "event" in body and "report_markdown" in body
    run_id = body["run"]["run_id"]
    event_id = body["event"]["event_id"]

    # Retrieve persisted run & review event tier
    get_run = client.get(f"/api/v1/attribution/v2/runs/{run_id}")
    assert get_run.status_code == 200
    assert get_run.json()["run_id"] == run_id

    rev = client.post(
        f"/api/v1/events/{event_id}/review",
        json={"validation_tier": "VERIFIED_INCIDENT", "reviewer": "Inspector"},
    )
    assert rev.status_code == 200
    assert rev.json()["event_validation_tier"] == "VERIFIED_INCIDENT"
