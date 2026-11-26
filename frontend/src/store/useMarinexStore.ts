import { create } from 'zustand';
import { VesselCandidate } from '../types';

export interface MapLayersState {
  observedSlicks: boolean;
  driftHindcast: boolean;
  inferredOrigin: boolean;
  aisTracks: boolean;
  candidateVessels: boolean;
  sarFootprint: boolean;
  sarRasterOverlay: boolean;
  originHeatmap: boolean;
  nasaGibsOverlay: boolean;
}

const BOOT_KEY = 'marinex_boot_v2';

function readBootCompleted(): boolean {
  if (typeof window === 'undefined') return true;
  if (import.meta.env.VITE_SKIP_INTRO === 'true') return true;
  return sessionStorage.getItem(BOOT_KEY) === '1';
}

export interface MarinexState {
  bootCompleted: boolean;
  completeBoot: () => void;

  sidebarCollapsed: boolean;
  toggleSidebar: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;

  selectedSlickId: string | null;
  setSelectedSlickId: (id: string | null) => void;
  mapFocusLngLat: [number, number] | null;
  setMapFocusLngLat: (lngLat: [number, number] | null) => void;

  sarOverlayOpacity: number;
  setSarOverlayOpacity: (opacity: number) => void;

  activeIncidentId: string;
  incidentStatus: 'CRITICAL' | 'INVESTIGATING' | 'MONITORING' | 'RESOLVED';
  setIncidentStatus: (status: 'CRITICAL' | 'INVESTIGATING' | 'MONITORING' | 'RESOLVED') => void;

  selectedCandidateMmsi: number | null;
  activeDrawerCandidate: VesselCandidate | null;
  isEvidenceDrawerOpen: boolean;
  openEvidenceDrawer: (candidate: VesselCandidate) => void;
  closeEvidenceDrawer: () => void;

  mapLayers: MapLayersState;
  toggleMapLayer: (layer: keyof MapLayersState) => void;
  setMapLayer: (layer: keyof MapLayersState, enabled: boolean) => void;
  sarOverlayAvailable: boolean;
  setSarOverlayAvailable: (v: boolean) => void;

  gibsLayerId: string;
  gibsDate: string;
  gibsOpacity: number;
  setGibsLayerId: (id: string) => void;
  setGibsDate: (d: string) => void;
  setGibsOpacity: (o: number) => void;

  timelineHours: number;
  isTimelinePlaying: boolean;
  setTimelineHours: (hours: number) => void;
  toggleTimelinePlay: () => void;

  pipelineNotice: string | null;
  setPipelineNotice: (notice: string | null) => void;
}

export const useMarinexStore = create<MarinexState>((set) => ({
  bootCompleted: readBootCompleted(),
  completeBoot: () => {
    if (typeof window !== 'undefined') sessionStorage.setItem(BOOT_KEY, '1');
    set({ bootCompleted: true });
  },

  sidebarCollapsed: false,
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),

  selectedSlickId: null,
  setSelectedSlickId: (id) => set({ selectedSlickId: id }),
  mapFocusLngLat: null,
  setMapFocusLngLat: (lngLat) => set({ mapFocusLngLat: lngLat }),

  sarOverlayOpacity: 0.55,
  setSarOverlayOpacity: (opacity) => set({ sarOverlayOpacity: Math.min(1, Math.max(0, opacity)) }),
  sarOverlayAvailable: false,
  setSarOverlayAvailable: (v) => set({ sarOverlayAvailable: v }),

  gibsLayerId: 'MODIS_Terra_CorrectedReflectance_TrueColor',
  gibsDate: '2024-01-15',
  gibsOpacity: 0.55,
  setGibsLayerId: (id) => set({ gibsLayerId: id }),
  setGibsDate: (d) => set({ gibsDate: d }),
  setGibsOpacity: (o) => set({ gibsOpacity: Math.min(1, Math.max(0, o)) }),

  activeIncidentId: 'INC-2026-ARABIAN-SEA-001',
  incidentStatus: 'CRITICAL',
  setIncidentStatus: (status) => set({ incidentStatus: status }),

  selectedCandidateMmsi: null,
  activeDrawerCandidate: null,
  isEvidenceDrawerOpen: false,
  openEvidenceDrawer: (candidate) =>
    set({
      selectedCandidateMmsi: candidate.vessel?.mmsi,
      activeDrawerCandidate: candidate,
      isEvidenceDrawerOpen: true,
    }),
  closeEvidenceDrawer: () => set({ isEvidenceDrawerOpen: false }),

  mapLayers: {
    observedSlicks: true,
    driftHindcast: true,
    inferredOrigin: true,
    aisTracks: true,
    candidateVessels: true,
    sarFootprint: true,
    sarRasterOverlay: false,
    originHeatmap: true,
    nasaGibsOverlay: false,
  },
  toggleMapLayer: (layer) =>
    set((s) => ({
      mapLayers: { ...s.mapLayers, [layer]: !s.mapLayers[layer] },
    })),
  setMapLayer: (layer, enabled) =>
    set((s) => ({
      mapLayers: { ...s.mapLayers, [layer]: enabled },
    })),

  timelineHours: 6.0,
  isTimelinePlaying: false,
  setTimelineHours: (hours) => set({ timelineHours: hours }),
  toggleTimelinePlay: () => set((s) => ({ isTimelinePlaying: !s.isTimelinePlaying })),

  pipelineNotice: null,
  setPipelineNotice: (notice) => set({ pipelineNotice: notice }),
}));
