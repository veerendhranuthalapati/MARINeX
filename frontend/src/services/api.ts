import axios from 'axios';
import type {
  SatelliteScene,
  OilSlick,
  EnvironmentalSnapshot,
  DriftSimulation,
  Vessel,
  AISPoint,
  VesselCandidate,
  Investigation,
  InvestigationReport,
  DetectionRunResult,
  Incident,
  EvidenceRecord,
} from '../types';

/**
 * Same-origin in development and production; both Vite and nginx proxy /api.
 */
const API_BASE_URL = import.meta.env.VITE_API_URL || '/api/v1';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 30000,
});

// Kept only in memory: a production token is never bundled or persisted.
let sessionToken: string | null = null;
export const setApiSessionToken = (token: string | null) => { sessionToken = token; };
export const verifyApiSessionToken = async (token: string) => {
  await axios.get(`${API_BASE_URL}/incidents`, { headers: { Authorization: `Bearer ${token}` }, timeout: 30000 });
};
api.interceptors.request.use((config) => {
  if (sessionToken) config.headers.set('Authorization', `Bearer ${sessionToken}`);
  return config;
});
api.interceptors.response.use(undefined, (error) => {
  if (error.response?.status === 401) {
    const sent = error.config?.headers?.Authorization;
    if (!sessionToken || sent === `Bearer ${sessionToken}`) {
      setApiSessionToken(null);
      window.dispatchEvent(new Event('marinex-auth-required'));
    }
  }
  return Promise.reject(error);
});

// ---------------------------------------------------------------------------
// Response mappers: convert backend (tested) contracts into the augmented
// frontend shapes consumed by pages/components. Backend remains source of truth.
// ---------------------------------------------------------------------------

interface BackendSlick {
  id: string;
  scene_id: string;
  geometry: { type: string; coordinates: number[][][] };
  area_km2: number;
  perimeter_km: number;
  centroid: number[];
  confidence: number;
  detection_method: string;
  detected_at: string;
  length_km: number;
  width_km: number;
  orientation_deg: number;
  compactness: number;
  attributes: Record<string, any>;
  created_at?: string;
}

const mapSlick = (s: BackendSlick): OilSlick => ({
  ...s,
  area_sqkm: s.area_km2,
  confidence_score: s.confidence,
  polygon_geojson: s.geometry,
  centroid_lon: s.centroid?.[0],
  centroid_lat: s.centroid?.[1],
});

interface BackendDrift {
  id: string;
  slick_id: string;
  direction: string;
  start_time: string;
  end_time: string;
  model_name: string;
  parameters: Record<string, any>;
  origin_geometry?: any;
  trajectory_geometry?: any;
  particles: Array<{ particle_id: number; coordinates: number[]; timestamp: string; status: string }>;
  uncertainty: Record<string, any>;
  probable_origin_time?: string;
  probable_origin_centroid?: number[];
  status: string;
  created_at: string;
}

const mapDrift = (d: BackendDrift): DriftSimulation => {
  const origin = d.probable_origin_centroid || [0, 0];
  return {
    ...d,
    origin_centroid_lon: origin[0],
    origin_centroid_lat: origin[1],
    hindcast_duration_hours: Number(d.parameters?.duration_hours ?? 0),
    origin_uncertainty_radius_km: Number(d.uncertainty?.diffusion_radius_km ?? 0),
  };
};

interface BackendCandidate {
  id: string;
  slick_id: string;
  vessel_id: string;
  vessel: Vessel;
  rank: number;
  overall_score: number;
  confidence: string;
  factors?: {
    proximity_score?: number;
    temporal_score?: number;
    trajectory_score?: number;
    behavior_score?: number;
  };
  metrics?: {
    closest_distance_km?: number;
    time_delta_minutes?: number;
    trajectory_intersects_origin?: boolean;
    transit_speed_knots?: number;
    speed_anomaly_detected?: boolean;
  };
  evidence?: string[];
  recommendation?: string;
  evaluated_at: string;
}

const mapCandidate = (c: BackendCandidate): VesselCandidate => ({
  ...c,
  factors: {
    proximity_score: c.factors?.proximity_score ?? 0,
    temporal_score: c.factors?.temporal_score ?? 0,
    trajectory_score: c.factors?.trajectory_score ?? 0,
    behavior_score: c.factors?.behavior_score ?? 0,
  },
  metrics: {
    closest_distance_km: c.metrics?.closest_distance_km ?? null,
    time_delta_minutes: c.metrics?.time_delta_minutes ?? null,
    trajectory_intersects_origin: c.metrics?.trajectory_intersects_origin ?? false,
    transit_speed_knots: c.metrics?.transit_speed_knots ?? null,
    speed_anomaly_detected: c.metrics?.speed_anomaly_detected ?? false,
  },
  evidence: c.evidence ?? [],
  recommendation: c.recommendation ?? '',
  ranking: c.rank,
  classification: c.rank === 1 ? 'PRIMARY_SUSPECT' : 'SECONDARY_SUSPECT',
  spatial_proximity_score: c.factors?.proximity_score,
  evidence_summary: {
    closest_distance_km: c.metrics?.closest_distance_km,
    speed_at_closest_knots: c.metrics?.transit_speed_knots,
    time_delta_minutes: c.metrics?.time_delta_minutes,
  },
  natural_language_explanation:
    c.recommendation || (c.evidence && c.evidence.length > 0 ? c.evidence.join(' ') : ''),
});

interface BackendAISPoint {
  id?: string;
  vessel_id?: string;
  timestamp: string;
  latitude: number;
  longitude: number;
  speed: number;
  course: number;
  heading: number;
  navigation_status: string;
}

const mapAISPoints = (points: BackendAISPoint[], mmsi: number): AISPoint[] =>
  points.map((p) => ({
    ...p,
    mmsi,
    speed_over_ground_knots: p.speed,
    course_over_ground_deg: p.course,
  }));

/** Map UI architecture ids to backend DetectionService method strings. */
export function mapUiDetectorToBackendMethod(detectorName: string): string {
  const key = detectorName.toLowerCase();
  if (key === 'classical' || key === 'classical_baseline') return 'CLASSICAL_BASELINE';
  if (key === 'mock' || key === 'mock_dl') return 'MOCK';
  if (key === 's1_soft_gate') return 'S1_SOFT_GATE';
  // unet / unetpp / segformer and aliases use the validated production checkpoint path
  if (['unet', 'unetpp', 'segformer', 'production_ml'].includes(key)) return 'PRODUCTION_ML';
  const upper = detectorName.toUpperCase();
  if (
    upper === 'PRODUCTION_ML' ||
    upper === 'S1_SOFT_GATE' ||
    upper === 'CLASSICAL_BASELINE' ||
    upper === 'MOCK'
  ) {
    return upper;
  }
  return 'PRODUCTION_ML';
}

// ---------------------------------------------------------------------------

export const MarineXApi = {
  // Health
  checkHealth: async () => {
    const res = await api.get('/health');
    return res.data;
  },

  // Scenes
  getScenes: async (): Promise<SatelliteScene[]> => {
    const res = await api.get('/scenes');
    return res.data.scenes ?? res.data;
  },

  getScene: async (sceneId: string): Promise<SatelliteScene> => {
    const res = await api.get(`/scenes/${sceneId}`);
    return res.data;
  },

  // Detection
  runDetection: async (
    sceneId: string,
    detectorName: string = 'unet',
    confidenceThreshold: number = 0.70,
    incidentId?: string
  ): Promise<DetectionRunResult> => {
    const method = mapUiDetectorToBackendMethod(detectorName);
    const res = await api.post(`/detection/run/${sceneId}`, null, {
      params: {
        method,
        confidence_threshold: confidenceThreshold,
        ...(incidentId ? { incident_id: incidentId } : {}),
      },
    });
    const slicks: OilSlick[] = res.data.map(mapSlick);
    return {
      scene_id: sceneId,
      detector_name: detectorName,
      confidence_threshold: confidenceThreshold,
      slicks_detected: slicks.length,
      slicks,
      slicks_found: slicks.length,
    };
  },

  // Slicks
  getSlicks: async (): Promise<OilSlick[]> => {
    const res = await api.get('/slicks');
    return (res.data.slicks ?? res.data).map(mapSlick);
  },

  getSlick: async (slickId: string): Promise<OilSlick> => {
    const res = await api.get(`/slicks/${slickId}`);
    return mapSlick(res.data);
  },

  // Environmental (keyed by slick, per backend contract)
  getEnvironmentalSnapshot: async (slickId: string): Promise<EnvironmentalSnapshot> => {
    const res = await api.get(`/environment/${slickId}`);
    return res.data;
  },

  // Drift Simulation
  runDriftHindcast: async (
    slickId: string,
    durationHours: number = 6.0,
    windFactor: number = 3.2
  ): Promise<DriftSimulation> => {
    const res = await api.post(`/drift/${slickId}/simulate`, {
      duration_hours: durationHours,
      direction: 'HINDCAST',
      wind_drift_factor: Math.max(0.01, Math.min(0.06, windFactor / 100)),
    });
    return mapDrift(res.data);
  },

  getDriftSimulation: async (slickId: string): Promise<DriftSimulation> => {
    const res = await api.get(`/drift/${slickId}`);
    return mapDrift(res.data);
  },

  // AIS & Vessels
  getVessels: async (): Promise<Vessel[]> => {
    const res = await api.get('/ais/corridor/all');
    const trajectories = res.data ?? [];
    const seen = new Map<string, Vessel>();
    trajectories.forEach((t: any) => {
      if (t?.vessel && !seen.has(t.vessel.id)) seen.set(t.vessel.id, t.vessel);
    });
    return Array.from(seen.values());
  },

  getAISPoints: async (): Promise<AISPoint[]> => {
    const res = await api.get('/ais/corridor/all');
    const trajectories = res.data ?? [];
    const points: AISPoint[] = [];
    trajectories.forEach((t: any) => {
      if (t?.vessel && t.points?.length) {
        points.push(...mapAISPoints(t.points, t.vessel.mmsi));
      }
    });
    return points;
  },

  getVesselTrajectory: async (vesselId: string): Promise<AISPoint[]> => {
    const res = await api.get(`/ais/trajectories/${vesselId}`);
    const traj = res.data;
    if (traj?.points) return mapAISPoints(traj.points, traj.vessel?.mmsi);
    return mapAISPoints(traj ?? [], (traj as any)?.vessel?.mmsi);
  },

  // Attribution
  runAttribution: async (params: {
    slick_id: string;
    search_radius_km?: number;
    time_window_hours_before?: number;
    time_window_hours_after?: number;
  }): Promise<VesselCandidate[]> => {
    const res = await api.post(`/attribution/${params.slick_id}/run`, {
      search_radius_km: params.search_radius_km ?? 35.0,
      time_window_hours_before: params.time_window_hours_before ?? 6.0,
      time_window_hours_after: params.time_window_hours_after ?? 2.0,
    });
    return (res.data.candidates ?? []).map(mapCandidate);
  },

  getCandidates: async (slickId: string): Promise<VesselCandidate[]> => {
    const res = await api.get(`/candidates/${slickId}`);
    return res.data.map(mapCandidate);
  },

  getLatestAttributionV2: async (slickId: string): Promise<any | null> => {
    try {
      return (await api.get(`/attribution/v2/${slickId}/latest`)).data;
    } catch (error) {
      if (axios.isAxiosError(error) && error.response?.status === 404) return null;
      throw error;
    }
  },

  runAttributionV2: async (
    slickId: string,
    opts?: {
      age_hours?: number[];
      drift_buffer_km?: number;
      allow_demo_env_fallback?: boolean;
      allow_unverified_upstream?: boolean;
    }
  ): Promise<any> => {
    const res = await api.post(`/attribution/v2/${slickId}/run`, opts ?? {});
    return res.data;
  },

  getAisCoverage: async (bbox: number[], startIso: string, endIso: string): Promise<any> => {
    const res = await api.get('/ais/coverage', {
      params: {
        min_lon: bbox[0],
        min_lat: bbox[1],
        max_lon: bbox[2],
        max_lat: bbox[3],
        start_time: startIso,
        end_time: endIso,
      },
    });
    return res.data;
  },

  // Investigations
  getInvestigations: async (): Promise<Investigation[]> => {
    const res = await api.get('/investigations');
    return res.data;
  },

  getInvestigation: async (slickId: string): Promise<Investigation> => {
    const res = await api.get(`/investigations/${slickId}`);
    return res.data;
  },

  updateInvestigation: async (
    slickId: string,
    data: { status?: string; priority_level?: string; analyst_notes?: string; assigned_analyst?: string }
  ) => {
    const res = await api.patch(`/investigations/${slickId}`, data);
    return res.data;
  },

  // Reports (keyed by slick_id per backend contract)
  generateReport: async (
    slickId: string,
    opts?: { analyst_name?: string; analyst_notes?: string; priority_level?: string }
  ): Promise<InvestigationReport> => {
    const res = await api.post(`/reports/${slickId}/generate`, {
      analyst_name: opts?.analyst_name ?? 'Lead Coast Guard Intelligence Analyst',
      analyst_notes: opts?.analyst_notes ?? null,
      priority_level: opts?.priority_level ?? 'HIGH',
    });
    return res.data;
  },

  getReport: async (slickId: string): Promise<InvestigationReport> => {
    const res = await api.get(`/reports/${slickId}`);
    return res.data;
  },

  // Demo Pipeline
  runDemoPipeline: async () => {
    const res = await api.post('/demo/run-e2e');
    return res.data;
  },

  // Incidents (central domain object - Phase 2)
  getIncidents: async (): Promise<Incident[]> => {
    const res = await api.get('/incidents');
    return res.data.incidents ?? res.data;
  },

  getIncident: async (incidentId: string): Promise<Incident> => {
    const res = await api.get(`/incidents/${incidentId}`);
    return res.data;
  },

  createIncident: async (data: {
    id?: string;
    title: string;
    description?: string;
    scenario?: string;
    centroid?: number[];
    bounding_box?: number[];
    status_label?: string;
  }): Promise<Incident> => {
    const res = await api.post(`/incidents`, data);
    return res.data;
  },

  runIncidentDetection: async (
    incidentId: string,
    sceneId: string,
    method: string = 'PRODUCTION_ML'
  ): Promise<{ status: string; slicks: OilSlick[] }> => {
    const res = await api.post(`/incidents/${incidentId}/detect`, null, {
      params: { scene_id: sceneId, method },
    });
    return res.data;
  },

  getIncidentEvidence: async (incidentId: string): Promise<EvidenceRecord[]> => {
    const res = await api.get(`/incidents/${incidentId}/evidence`);
    return res.data.evidence_records ?? res.data;
  },

  getIncidentOrigin: async (incidentId: string): Promise<any> => {
    const res = await api.get(`/incidents/${incidentId}/origin`);
    return res.data;
  },

  getIncidentReport: async (incidentId: string): Promise<any> => {
    const res = await api.get(`/incidents/${incidentId}/report`);
    return res.data;
  },

  // ML Intelligence
  getMlCard: async (): Promise<any> => (await api.get('/ml/card')).data,
  getMlValidation: async (): Promise<any> => (await api.get('/ml/validation')).data,
  getRealS1Track: async (): Promise<any> => (await api.get('/ml/real-s1-track')).data,
  getSosVvTrack: async (): Promise<any> => (await api.get('/ml/sos-vv-track')).data,

  // Explainability
  getExplainabilityValidation: async (): Promise<any> => (await api.get('/explainability/validation')).data,

  // Demo Cases
  runDemoCase: async (caseId: string): Promise<any> => (await api.post(`/demo/cases/${caseId}`)).data,

  // Incident Detail (for Evidence Graph)
  getIncidentDetail: async (incidentId: string): Promise<any> => (await api.get(`/incidents/${incidentId}`)).data,

  // NASA Earthdata / ASF
  getEarthdataSources: async (probe = false): Promise<any> => (await api.get('/earthdata/sources', { params: { probe }, timeout: probe ? 90000 : 30000 })).data,
  getEarthdataAuthStatus: async (): Promise<any> => (await api.get('/earthdata/auth/status')).data,
  getResearchLinks: async (): Promise<any> => (await api.get('/earthdata/research/links')).data,
  asfSearch: async (params: {
    west: number;
    south: number;
    east: number;
    north: number;
    start: string;
    end: string;
  }) =>
    (
      await api.post('/earthdata/asf/search', {
        bbox: { west: params.west, south: params.south, east: params.east, north: params.north },
        start: params.start,
        end: params.end,
      }, { timeout: 90000 })
    ).data,
  asfVertexUrl: async (params: {
    west: number;
    south: number;
    east: number;
    north: number;
    start: string;
    end: string;
  }) =>
    (
      await api.get('/earthdata/asf/vertex-url', {
        params,
      })
    ).data,
  asfQueueDownload: async (granuleName: string, incidentId?: string) =>
    (await api.post('/earthdata/asf/downloads', { granule_name: granuleName, incident_id: incidentId })).data,
  getHyp3Status: async (): Promise<any> => (await api.get('/earthdata/hyp3/status')).data,
  submitHyp3Rtc: async (granuleName: string, incidentId?: string) =>
    (await api.post('/earthdata/hyp3/jobs/rtc', { granule_name: granuleName, incident_id: incidentId })).data,
  fetchOscarPoint: async (body: { latitude: number; longitude: number; timestamp: string; incident_id?: string }) =>
    (await api.post('/earthdata/oscar/point', body)).data,
  getGibsLayers: async (): Promise<any[]> => (await api.get('/earthdata/gibs/layers')).data,
  getHyp3Compatibility: async (): Promise<any> => (await api.get('/earthdata/compatibility/hyp3')).data,

  getSosVvExperimentalInfo: async (): Promise<SosVvModelInfo> => {
    const res = await api.get('/ml/sos-vv/experimental/info');
    return res.data;
  },

  runSosVvExperimentalInfer: async (
    file: File,
    threshold: number = 0.5,
    includeVisualization = true,
    forceCpu = false
  ): Promise<SosVvInferenceResult> => {
    const form = new FormData();
    form.append('file', file);
    const res = await api.post('/ml/sos-vv/experimental/infer', form, {
      params: {
        threshold,
        include_visualization: includeVisualization,
        force_cpu: forceCpu,
      },
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 120000,
    });
    return res.data;
  },

  getCantarellV3ExperimentalInfo: async (): Promise<CantarellV3ModelInfo> => {
    const res = await api.get('/ml/cantarell-v3/experimental/info');
    return res.data;
  },

  runCantarellV3ExperimentalInfer: async (
    file: File,
    threshold: number = 0.5,
    includeVisualization = true,
    forceCpu = true
  ): Promise<CantarellV3InferenceResult> => {
    const form = new FormData();
    form.append('file', file);
    const res = await api.post('/ml/cantarell-v3/experimental/infer', form, {
      params: {
        threshold,
        include_visualization: includeVisualization,
        force_cpu: forceCpu,
      },
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 300000,
    });
    return res.data;
  },
};

export interface SosVvModelInfo {
  model_id: string;
  model_version: string;
  experimental: boolean;
  status: string;
  checkpoint_sha256?: string;
  input_requirements?: Record<string, unknown>;
  preprocessing?: Record<string, unknown>;
  provenance?: {
    val_metrics_epoch_3?: Record<string, number>;
    recommended_threshold?: number;
  };
  error?: string;
}

export interface SosVvInferenceResult {
  model_id: string;
  model_version: string;
  experimental: boolean;
  status: string;
  threshold: number;
  processing_duration_ms: number;
  output_shape: number[];
  disclaimer: string;
  segmentation: {
    foreground_pixel_fraction: number;
    probability_min: number;
    probability_max: number;
    probability_mean: number;
  };
  visualization?: {
    original_png_base64?: string;
    binary_mask_png_base64?: string;
    probability_heatmap_png_base64?: string;
    overlay_png_base64?: string;
  };
}

export type CantarellV3ModelInfo = SosVvModelInfo;
export type CantarellV3InferenceResult = SosVvInferenceResult;

export default api;
