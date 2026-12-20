import math
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
import numpy as np
from app.utils.geo import (
    create_convex_hull_geojson,
    haversine_km,
)
from app.schemas.drift import DriftSimulationRequest, DriftSimulationResponse
from app.core.logging import logger


class DriftSimulationService(ABC):
    """
    Abstract interface for Marine Oil Drift and Hindcasting Simulation.
    Enables swapping between the Lagrangian baseline and OpenDrift / OpenOil engines.
    """

    @abstractmethod
    def simulate(
        self,
        slick_id: str,
        centroid: List[float],
        start_time: datetime,
        req: DriftSimulationRequest,
        wind_u: float,
        wind_v: float,
        current_u: float,
        current_v: float,
    ) -> DriftSimulationResponse:
        pass


class MockDriftService(DriftSimulationService):
    """
    Lagrangian Particle Drift Simulation Service (Baseline / Hindcasting Engine).

    Features:
    - Backward-in-time trajectory integration (hindcast) to infer spill release location and time.
    - Combined advection using ocean current vectors + leeway wind drift factor (~3.2%).
    - Stochastic horizontal turbulent eddy diffusion modeling uncertainty growth over time.
    - Produces a probable origin centroid, uncertainty polygon (convex hull), and particle dispersion cloud.

    DISCLAIMER:
    This baseline model is intended for demonstration, testing, and initial triage.
    It does not incorporate full 3D hydrodynamic wave-induced Stokes drift or evaporation weathering
    which will be handled by the future OpenDrift/OpenOil adapter.
    """

    def __init__(self, default_wind_factor: float = 0.032, default_diffusion: float = 10.0):
        self.default_wind_factor = default_wind_factor
        self.default_diffusion = default_diffusion

    def simulate(
        self,
        slick_id: str,
        centroid: List[float],  # [lon, lat]
        start_time: datetime,
        req: DriftSimulationRequest,
        wind_u: float,
        wind_v: float,
        current_u: float,
        current_v: float,
    ) -> DriftSimulationResponse:
        sim_id = f"drift_sim_{slick_id[:16]}_{uuid.uuid4().hex[:6]}"
        duration_seconds = int(req.duration_hours * 3600)
        dt = req.time_step_seconds
        num_steps = max(1, duration_seconds // dt)
        num_particles = req.num_particles

        wind_factor = req.wind_drift_factor or self.default_wind_factor
        diffusion = req.diffusion_coefficient if req.diffusion_coefficient is not None else self.default_diffusion

        # Use overrides if provided
        w_u = req.custom_wind_u if req.custom_wind_u is not None else wind_u
        w_v = req.custom_wind_v if req.custom_wind_v is not None else wind_v
        c_u = req.custom_current_u if req.custom_current_u is not None else current_u
        c_v = req.custom_current_v if req.custom_current_v is not None else current_v

        # Net drift velocity vector (m/s)
        # v_total = v_current + alpha * v_wind
        u_drift = c_u + wind_factor * w_u
        v_drift = c_v + wind_factor * w_v

        is_hindcast = req.direction.upper() == "HINDCAST"
        # If hindcast, propagate backwards in time
        direction_sign = -1.0 if is_hindcast else 1.0

        # Initial particle positions centered around slick centroid [lon, lat]
        init_lon, init_lat = centroid[0], centroid[1]
        mean_lat_rad = math.radians(init_lat)
        m_per_deg_lat = 111132.0
        m_per_deg_lon = 111320.0 * math.cos(mean_lat_rad)

        # Initialize particles with a small initial slick radius perturbation
        rng = np.random.default_rng(42)
        p_x = rng.normal(0, 150.0, size=num_particles)
        p_y = rng.normal(0, 150.0, size=num_particles)

        # Diffusion step size in meters: sigma = sqrt(2 * D * dt)
        diffusion_sigma = math.sqrt(2.0 * max(0.1, diffusion) * dt)

        # Track mean centerline trajectory
        trajectory_coords: List[List[float]] = [[round(init_lon, 5), round(init_lat, 5)]]

        # Integrate through time
        for step in range(num_steps):
            # Advection
            p_x += direction_sign * u_drift * dt
            p_y += direction_sign * v_drift * dt

            # Turbulent diffusion perturbation
            p_x += rng.normal(0, diffusion_sigma, size=num_particles)
            p_y += rng.normal(0, diffusion_sigma, size=num_particles)

            # Record trajectory waypoint
            mean_x_m = float(np.mean(p_x))
            mean_y_m = float(np.mean(p_y))
            waypoint_lon = init_lon + mean_x_m / m_per_deg_lon
            waypoint_lat = init_lat + mean_y_m / m_per_deg_lat
            trajectory_coords.append([round(waypoint_lon, 5), round(waypoint_lat, 5)])

        # Final end time
        if is_hindcast:
            end_time = start_time - timedelta(seconds=duration_seconds)
            origin_time = end_time
            origin_lon = float(np.mean(p_x)) / m_per_deg_lon + init_lon
            origin_lat = float(np.mean(p_y)) / m_per_deg_lat + init_lat
        else:
            end_time = start_time + timedelta(seconds=duration_seconds)
            origin_time = start_time
            origin_lon = init_lon
            origin_lat = init_lat

        # Final particle coordinates in WGS84
        p_lons = init_lon + p_x / m_per_deg_lon
        p_lats = init_lat + p_y / m_per_deg_lat
        final_points = [[float(lo), float(la)] for lo, la in zip(p_lons, p_lats)]

        # Origin uncertainty polygon: convex hull around final dispersed particles
        origin_poly_geojson = create_convex_hull_geojson(final_points)

        # Particle subsample for front-end rendering (up to 80 particles to keep payload light)
        particle_samples = []
        step_stride = max(1, num_particles // 80)
        for i in range(0, num_particles, step_stride):
            particle_samples.append({
                "particle_id": i,
                "coordinates": [round(float(p_lons[i]), 5), round(float(p_lats[i]), 5)],
                "timestamp": end_time.isoformat(),
                "status": "active",
            })

        trajectory_geojson = {
            "type": "LineString",
            "coordinates": trajectory_coords,
        }

        # Hindcast drift distance
        total_drift_km = haversine_km(init_lat, init_lon, origin_lat, origin_lon)

        uncertainty_meta = {
            "diffusion_radius_km": round(float(np.std(p_x) / 1000.0) * 1.96, 2),
            "confidence_interval": "95%",
            "total_drift_distance_km": round(total_drift_km, 2),
            "drift_speed_knots": round(math.sqrt(u_drift**2 + v_drift**2) * 1.94384, 2),
        }

        return DriftSimulationResponse(
            id=sim_id,
            slick_id=slick_id,
            direction=req.direction.upper(),
            start_time=start_time,
            end_time=end_time,
            model_name="LAGRANGIAN_MONTE_CARLO_DRIFT_v1",
            parameters={
                "duration_hours": req.duration_hours,
                "time_step_seconds": dt,
                "num_particles": num_particles,
                "wind_drift_factor": wind_factor,
                "diffusion_coefficient": diffusion,
                "net_u_mps": round(u_drift, 3),
                "net_v_mps": round(v_drift, 3),
                "is_baseline": True,
            },
            origin_geometry=origin_poly_geojson,
            trajectory_geometry=trajectory_geojson,
            particles=particle_samples,
            uncertainty=uncertainty_meta,
            probable_origin_time=origin_time,
            probable_origin_centroid=[round(origin_lon, 5), round(origin_lat, 5)],
            status="COMPLETED",
            created_at=datetime.now(timezone.utc),
        )


class LagrangianEnsembleDriftEngine:
    """
    Multi-Hypothesis, Time-Varying 2D Surface Lagrangian Drift & Backtracking Engine (v2).

    Evaluates time-varying wind/current forcing f(lon, lat, t_utc), propagates windage
    uncertainty alpha ~ U(alpha_min, alpha_max) and forcing uncertainty sigma_env,
    generates per-age-hypothesis 95% and 50% origin hulls, and computes forward-drift
    footprint overlap with the observed spill polygon.
    """

    MODEL_NAME = "LAGRANGIAN_ENSEMBLE_DRIFT_v2"

    def __init__(
        self,
        windage_range: tuple[float, float] = (0.025, 0.038),
        default_diffusion: float = 12.0,
        forcing_uncertainty_mps: float = 0.08,
        seed: int = 42,
    ):
        self.windage_range = windage_range
        self.default_diffusion = default_diffusion
        self.forcing_uncertainty_mps = forcing_uncertainty_mps
        self.seed = seed

    def simulate_ensemble(
        self,
        *,
        slick_id: str,
        seed_points: List[List[float]],
        start_time: datetime,
        duration_hours: float,
        direction: str,
        forcing_fn: Any,
        time_step_seconds: int = 900,
        num_particles: int = 240,
        diffusion_coefficient: Optional[float] = None,
    ) -> Dict[str, Any]:
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        is_hindcast = direction.upper() == "HINDCAST"
        sign = -1.0 if is_hindcast else 1.0
        dt = max(60, int(time_step_seconds))
        dur_s = max(dt, int(round(duration_hours * 3600)))
        n_steps = max(1, dur_s // dt)
        diff = self.default_diffusion if diffusion_coefficient is None else diffusion_coefficient

        rng = np.random.default_rng(self.seed)
        seeds_arr = np.asarray(seed_points, dtype=float)
        idx = rng.integers(0, len(seeds_arr), size=num_particles)
        p_lon = seeds_arr[idx, 0].copy()
        p_lat = seeds_arr[idx, 1].copy()

        mean_lat = float(np.mean(p_lat))
        m_per_lat = 111132.0
        m_per_lon = max(1e3, 111320.0 * math.cos(math.radians(mean_lat)))
        p_lon += rng.normal(0.0, 150.0, size=num_particles) / m_per_lon
        p_lat += rng.normal(0.0, 150.0, size=num_particles) / m_per_lat

        alphas = rng.uniform(self.windage_range[0], self.windage_range[1], size=num_particles)
        env_bias_u = rng.normal(0.0, self.forcing_uncertainty_mps, size=num_particles)
        env_bias_v = rng.normal(0.0, self.forcing_uncertainty_mps, size=num_particles)
        sigma_diff = math.sqrt(2.0 * max(0.05, diff) * dt)

        init_lon, init_lat = float(np.mean(seeds_arr[:, 0])), float(np.mean(seeds_arr[:, 1]))
        centerline: List[List[float]] = [[round(init_lon, 5), round(init_lat, 5)]]

        for step in range(n_steps):
            t_cur = start_time + timedelta(seconds=sign * step * dt)
            c_lon, c_lat = float(np.mean(p_lon)), float(np.mean(p_lat))
            wu, wv, cu, cv = forcing_fn(c_lon, c_lat, t_cur)

            u_eff = cu + alphas * wu + env_bias_u
            v_eff = cv + alphas * wv + env_bias_v
            dx = sign * u_eff * dt + rng.normal(0.0, sigma_diff, size=num_particles)
            dy = sign * v_eff * dt + rng.normal(0.0, sigma_diff, size=num_particles)

            local_m_lon = max(1e3, 111320.0 * math.cos(math.radians(float(np.mean(p_lat)))))
            p_lon += dx / local_m_lon
            p_lat += dy / m_per_lat
            centerline.append([round(float(np.mean(p_lon)), 5), round(float(np.mean(p_lat)), 5)])

        end_time = start_time + timedelta(seconds=sign * n_steps * dt)
        final_pts = [[float(lo), float(la)] for lo, la in zip(p_lon, p_lat)]
        hull_95 = create_convex_hull_geojson(final_pts)

        med_lon, med_lat = float(np.median(p_lon)), float(np.median(p_lat))
        dists = np.hypot((p_lon - med_lon) * m_per_lon, (p_lat - med_lat) * m_per_lat)
        keep_n = max(3, num_particles // 2)
        core_idx = np.argsort(dists)[:keep_n]
        core_pts = [[float(p_lon[i]), float(p_lat[i])] for i in core_idx]
        hull_50 = create_convex_hull_geojson(core_pts)

        stride = max(1, num_particles // 80)
        particles = [
            {
                "particle_id": int(i),
                "coordinates": [round(float(p_lon[i]), 5), round(float(p_lat[i]), 5)],
                "timestamp": end_time.isoformat(),
                "status": "active",
            }
            for i in range(0, num_particles, stride)
        ]

        spread_km = round(float(np.percentile(dists, 95)) / 1000.0, 2)
        drift_dist_km = round(haversine_km(init_lat, init_lon, med_lat, med_lon), 2)

        return {
            "simulation_id": f"ens_{slick_id[:12]}_{int(duration_hours * 10)}_{uuid.uuid4().hex[:6]}",
            "model_name": self.MODEL_NAME,
            "direction": direction.upper(),
            "duration_hours": duration_hours,
            "start_time_utc": start_time,
            "end_time_utc": end_time,
            "probable_centroid": [round(med_lon, 5), round(med_lat, 5)],
            "origin_hull_95": hull_95,
            "origin_hull_50": hull_50,
            "trajectory_geometry": {"type": "LineString", "coordinates": centerline},
            "particles": particles,
            "final_points": final_pts,
            "uncertainty": {
                "spread_95_km": spread_km,
                "drift_distance_km": drift_dist_km,
                "windage_range": list(self.windage_range),
                "forcing_uncertainty_mps": self.forcing_uncertainty_mps,
                "approximation_note": "2D surface Lagrangian approximation without 3D oil weathering.",
            },
        }

    def simulate_multi_age_hindcast(
        self,
        *,
        slick_id: str,
        seed_points: List[List[float]],
        acquisition_time_utc: datetime,
        age_hours_list: List[float],
        forcing_fn: Any,
        num_particles: int = 200,
    ) -> Dict[str, Any]:
        hypotheses: List[Dict[str, Any]] = []
        all_final_pts: List[List[float]] = []
        for age_h in sorted(set(age_hours_list)):
            res = self.simulate_ensemble(
                slick_id=slick_id,
                seed_points=seed_points,
                start_time=acquisition_time_utc,
                duration_hours=age_h,
                direction="HINDCAST",
                forcing_fn=forcing_fn,
                num_particles=num_particles,
            )
            hypotheses.append(res)
            all_final_pts.extend(res["final_points"])

        union_hull = create_convex_hull_geojson(all_final_pts) if all_final_pts else None
        return {
            "slick_id": slick_id,
            "model_name": self.MODEL_NAME,
            "acquisition_time_utc": acquisition_time_utc,
            "hypotheses": hypotheses,
            "union_origin_hull": union_hull,
        }

    def forward_footprint_overlap(
        self,
        *,
        release_point: List[float],
        release_time_utc: datetime,
        acquisition_time_utc: datetime,
        observed_polygon_coords: List[List[float]],
        forcing_fn: Any,
        num_particles: int = 160,
    ) -> Dict[str, Any]:
        """Simulate forward drift from candidate release (lon, lat, t) to t_acq and measure IoU."""
        from shapely.geometry import Polygon

        dur_h = (acquisition_time_utc - release_time_utc).total_seconds() / 3600.0
        if dur_h <= 0.05:
            return {"iou": 0.0, "containment": 0.0, "duration_hours": round(dur_h, 2), "available": False}

        sim = self.simulate_ensemble(
            slick_id="fwd_check",
            seed_points=[release_point],
            start_time=release_time_utc,
            duration_hours=min(72.0, dur_h),
            direction="FORECAST",
            forcing_fn=forcing_fn,
            num_particles=num_particles,
        )
        obs_poly = Polygon(observed_polygon_coords)
        pred_coords = sim["origin_hull_95"]["coordinates"][0]
        pred_poly = Polygon(pred_coords)
        if not obs_poly.is_valid:
            obs_poly = obs_poly.buffer(0)
        if not pred_poly.is_valid:
            pred_poly = pred_poly.buffer(0)
        if obs_poly.is_empty or pred_poly.is_empty:
            return {"iou": 0.0, "containment": 0.0, "duration_hours": round(dur_h, 2), "available": True}

        inter = obs_poly.intersection(pred_poly).area
        union = obs_poly.union(pred_poly).area
        iou = inter / union if union > 0 else 0.0
        containment = inter / obs_poly.area if obs_poly.area > 0 else 0.0
        return {
            "iou": round(float(iou), 4),
            "containment": round(float(containment), 4),
            "duration_hours": round(dur_h, 2),
            "predicted_centroid": sim["probable_centroid"],
            "predicted_footprint": sim["origin_hull_95"],
            "available": True,
        }
