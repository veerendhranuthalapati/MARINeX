import React from 'react';
import { useNavigate } from 'react-router-dom';
import type { OilSlick, VesselCandidate, EnvironmentalSnapshot, DriftSimulation } from '../../types';
import { ProvenanceLabel } from '../ui/ProvenanceLabel';
import { InvestigationWorkflow, buildWorkflowFromState } from './InvestigationWorkflow';
import { slickLngLat } from '../../utils/geospatial';
import { ArrowRight, AlertCircle } from 'lucide-react';

interface InvestigationContextPanelProps {
  slick: OilSlick | null;
  candidates: VesselCandidate[];
  env: EnvironmentalSnapshot | null;
  drift: DriftSimulation | null;
  evidenceCount: number;
  incidentId?: string;
  loading?: boolean;
  onOpenCandidate?: (c: VesselCandidate) => void;
}

export const InvestigationContextPanel: React.FC<InvestigationContextPanelProps> = ({
  slick,
  candidates,
  env,
  drift,
  evidenceCount,
  incidentId,
  loading,
  onOpenCandidate,
}) => {
  const navigate = useNavigate();

  if (loading) {
    return (
      <div className="h-full flex items-center justify-center text-xs font-mono text-mx-muted animate-pulse">
        Loading investigation context…
      </div>
    );
  }

  if (!slick) {
    return (
      <div className="h-full p-6 flex flex-col justify-center text-center space-y-3">
        <AlertCircle className="w-8 h-8 text-mx-muted mx-auto" />
        <h2 className="text-sm font-heading font-semibold text-mx-text">Command overview</h2>
        <p className="text-xs text-mx-secondary leading-relaxed">
          Select a detection on the map or run the demo pipeline. The panel shows only backend-provided
          segmentation, drift, AIS, and ranking data.
        </p>
        <ProvenanceLabel category="UNAVAILABLE" />
      </div>
    );
  }

  const ll = slickLngLat(slick);
  const workflow = buildWorkflowFromState({
    hasScene: !!slick.scene_id,
    hasSlick: true,
    hasSegmentation: slick.detection_method != null,
    hasEnv: !!env,
    hasDrift: !!drift,
    hasAis: candidates.length > 0,
    hasCandidates: candidates.length > 0,
    hasEvidence: evidenceCount > 0,
    hasReport: false,
  });

  const conf = slick.confidence_score ?? slick.confidence;

  return (
    <div className="h-full flex flex-col overflow-hidden">
      <div className="p-4 border-b border-mx-border space-y-3">
        <div className="flex items-start justify-between gap-2">
          <div>
            <p className="text-[10px] font-mono uppercase text-mx-muted">Detection</p>
            <h2 className="text-base font-heading font-bold text-mx-text break-all">{slick.id}</h2>
          </div>
          <ProvenanceLabel category="MODEL OUTPUT" />
        </div>
        <InvestigationWorkflow steps={workflow} />
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-5 text-xs font-mono">
        <section className="space-y-2">
          <h3 className="text-[10px] uppercase tracking-widest text-mx-muted">Summary</h3>
          <div className="grid grid-cols-2 gap-2">
            <div className="p-2 rounded-lg bg-mx-bg border border-mx-border">
              <span className="text-mx-muted block text-[9px]">Acquired</span>
              <span className="text-mx-text">{slick.detected_at ? new Date(slick.detected_at).toUTCString().slice(0, 22) : '—'}</span>
            </div>
            <div className="p-2 rounded-lg bg-mx-bg border border-mx-border">
              <span className="text-mx-muted block text-[9px]">Location</span>
              <span className="text-mx-text">
                {ll ? `${ll[1].toFixed(4)}°N, ${ll[0].toFixed(4)}°E` : 'Not georeferenced'}
              </span>
            </div>
            <div className="p-2 rounded-lg bg-mx-bg border border-mx-border">
              <span className="text-mx-muted block text-[9px]">Area</span>
              <span className="text-mx-text">
                {(slick.area_sqkm ?? slick.area_km2) != null
                  ? `${(slick.area_sqkm ?? slick.area_km2).toFixed(3)} km²`
                  : '—'}
              </span>
            </div>
            <div className="p-2 rounded-lg bg-mx-bg border border-mx-border">
              <span className="text-mx-muted block text-[9px]">Model score</span>
              <span className="text-mx-text">
                {conf != null ? `${(conf * 100).toFixed(1)}% (calibrated segmenter)` : '—'}
              </span>
            </div>
          </div>
          <p className="text-[10px] text-mx-muted">
            Method: {slick.detection_method || '—'} • Scene: {slick.scene_id}
          </p>
        </section>

        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-[10px] uppercase tracking-widest text-mx-muted">Drift</h3>
            <ProvenanceLabel category={drift ? 'SIMULATED' : 'UNAVAILABLE'} />
          </div>
          {drift ? (
            <p className="text-mx-secondary">
              Model {drift.model_name || '—'} •{' '}
              {drift.hindcast_duration_hours != null ? `${drift.hindcast_duration_hours}h hindcast` : 'duration n/a'}
            </p>
          ) : (
            <p className="text-mx-muted">No drift simulation loaded for this slick.</p>
          )}
        </section>

        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-[10px] uppercase tracking-widest text-mx-muted">AIS candidates</h3>
            <ProvenanceLabel category="CANDIDATE" />
          </div>
          {candidates.length === 0 ? (
            <p className="text-mx-muted">No ranked vessels from backend.</p>
          ) : (
            <ul className="space-y-2">
              {candidates.slice(0, 4).map((c) => (
                <li key={c.id}>
                  <button
                    type="button"
                    onClick={() => onOpenCandidate?.(c)}
                    className="w-full text-left p-2 rounded-lg border border-mx-border hover:border-mx-accent/40 bg-mx-bg transition-colors"
                  >
                    <span className="text-mx-text font-semibold block">
                      {c.vessel?.vessel_name || `MMSI ${c.vessel?.mmsi}`}
                    </span>
                    <span className="text-mx-muted text-[10px]">
                      Rank {c.ranking ?? '—'} • score{' '}
                      {c.overall_score != null ? `${Math.round(c.overall_score)}` : '—'} (investigative lead)
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        <button
          type="button"
          onClick={() =>
            navigate(incidentId ? `/investigation?incidentId=${incidentId}` : '/investigation')
          }
          className="w-full flex items-center justify-center gap-2 py-2.5 rounded-lg bg-mx-primary text-white text-[10px] font-mono uppercase tracking-wider hover:bg-mx-accent"
        >
          Open full investigation
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
};
