import React, { useEffect, useState, useCallback } from 'react';
import { Link } from 'react-router-dom';
import {
  GitBranch,
  Play,
  RefreshCw,
  AlertTriangle,
  CheckCircle,
  MapPin,
  Clock,
  Camera,
  Anchor,
  Ship,
  Wind,
  FileText,
} from 'lucide-react';
import { MarineXApi } from '../services/api';
import { DemoCaseBar } from '../components/investigation/DemoCaseBar';
import type { Incident } from '../types';

const TYPE_COLORS: Record<string, { bg: string; border: string; text: string; icon: React.FC<any> }> = {
  DETECTION: { bg: 'bg-mx-panel', border: 'border-mx-border', text: 'token-info', icon: Camera },
  SLICK: { bg: 'bg-mx-panel', border: 'border-mx-border', text: 'token-warn', icon: AlertTriangle },
  ENVIRONMENT: { bg: 'bg-mx-panel', border: 'border-mx-border', text: 'token-ok', icon: Wind },
  DRIFT: { bg: 'bg-mx-panel', border: 'border-mx-border', text: 'token-warn', icon: GitBranch },
  AIS: { bg: 'bg-mx-panel', border: 'border-mx-border', text: 'token-info', icon: Ship },
  CANDIDATE: { bg: 'bg-mx-panel', border: 'border-mx-border', text: 'token-warn', icon: Anchor },
  REPORT: { bg: 'bg-mx-panel/60', border: 'border-mx-border/60', text: 'text-mx-secondary', icon: FileText },
};

const STATUS_COLORS: Record<string, string> = {
  OBSERVED: 'bg-mx-panel border-mx-border token-info',
  ML_SEGMENTED: 'bg-mx-panel border-mx-border token-ok',
  INFERRED: 'bg-mx-panel border-mx-border token-warn',
  SIMULATED: 'bg-mx-panel border-mx-border token-info',
  TRACKED: 'bg-mx-panel border-mx-border token-info',
  CANDIDATE: 'bg-mx-panel border-mx-border token-warn',
  DEMO_DATA: 'bg-mx-elevated/60 border-mx-border/60 text-mx-secondary',
};

const StatusBadge: React.FC<{ status: string }> = ({ status }) => {
  const cls = STATUS_COLORS[status] || 'bg-mx-panel/60 border-mx-border/60 text-mx-secondary';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded border text-[10px] font-mono font-bold uppercase ${cls}`}>
      {status}
    </span>
  );
};

export const EvidenceGraphPage: React.FC = () => {
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selectedIncidentId, setSelectedIncidentId] = useState<string>('');
  const [incident, setIncident] = useState<any>(null);
  const [evidenceRecords, setEvidenceRecords] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [demoResult, setDemoResult] = useState<any>(null);
  const [runningDemo, setRunningDemo] = useState(false);

  const loadIncidentDetail = useCallback(async (incidentId: string) => {
    if (!incidentId) return;
    setLoading(true);
    setError(null);
    try {
      const detail = await MarineXApi.getIncidentDetail(incidentId);
      setIncident(detail);
      setEvidenceRecords(detail.evidence_records || []);
    } catch (err: any) {
      setError(err?.message || 'Failed to load incident data');
    } finally {
      setLoading(false);
    }
  }, []);

  const loadIncidentsList = useCallback(async (keepSelection = true) => {
    setError(null);
    try {
      const raw = await MarineXApi.getIncidents();
      const list = Array.isArray(raw) ? raw : (raw as any).incidents ?? [];
      setIncidents(list);
      if (list.length === 0) {
        setError('No incidents available');
        setLoading(false);
        return;
      }
      setSelectedIncidentId((prev) => {
        if (keepSelection && prev && list.some((i: Incident) => i.id === prev)) return prev;
        return list[0].id;
      });
    } catch (err: any) {
      setError(err?.message || 'Failed to load incidents');
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadIncidentsList(false);
  }, [loadIncidentsList]);

  useEffect(() => {
    if (selectedIncidentId) {
      void loadIncidentDetail(selectedIncidentId);
    }
  }, [selectedIncidentId, loadIncidentDetail]);

  const handleRunDemo = async () => {
    setRunningDemo(true);
    try {
      const result = await MarineXApi.runDemoCase('incident_complete');
      setDemoResult(result);
      await loadIncidentsList();
    } catch (err: any) {
      setDemoResult({ error: err?.message || 'Demo case failed' });
    } finally {
      setRunningDemo(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <span className="text-xs font-mono text-mx-muted animate-pulse">
          Loading evidence graph...
        </span>
      </div>
    );
  }

  if (error) {
    if (error === 'No incidents available') {
      return (
        <section className="workspace-empty-state">
          <div className="workspace-empty-icon"><GitBranch size={22} /></div>
          <p className="workspace-empty-kicker">EVIDENCE LEDGER</p>
          <h1>No incidents to explore yet.</h1>
          <p>Evidence records appear here when an incident is available. Open the case board to continue your investigation.</p>
          <Link className="mx-btn-primary" to="/investigations">Open investigations <span aria-hidden="true">↗</span></Link>
        </section>
      );
    }
    return (
      <div role="alert" className="p-8 rounded-xl border border-mx-border bg-mx-panel text-xs font-mono token-bad space-y-3">
        {error}
        <div><button type="button" className="mx-btn-ghost" onClick={() => { if (selectedIncidentId) void loadIncidentDetail(selectedIncidentId); else { setLoading(true); void loadIncidentsList(false); } }}>Try again</button></div>
      </div>
    );
  }

  // Group evidence by type
  const grouped: Record<string, any[]> = {};
  evidenceRecords.forEach((rec) => {
    const t = rec.evidence_type || 'UNKNOWN';
    if (!grouped[t]) grouped[t] = [];
    grouped[t].push(rec);
  });

  const typeOrder = ['DETECTION', 'SLICK', 'ENVIRONMENT', 'DRIFT', 'AIS', 'CANDIDATE', 'REPORT'];
  const orderedTypes = typeOrder.filter((t) => grouped[t]?.length > 0);
  const uniqueTypes = Object.keys(grouped).filter((t) => !orderedTypes.includes(t));
  orderedTypes.push(...uniqueTypes);

  const typeCount = Object.keys(grouped).length;
  const uniqueStatusLabels = Array.from(
    new Set(
      evidenceRecords
        .map((r) => r.status_label)
        .filter((s): s is string => typeof s === 'string' && s.length > 0)
    )
  );
  const incidentStatus = incident?.status_label || incident?.scientific_status_label || null;

  return (
    <div className="space-y-12">
      {/* Editorial Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-8 border-b border-mx-border/80">
        <div className="space-y-3">
          <span className="text-[10px] font-mono tracking-widest uppercase text-mx-secondary px-2 py-0.5 border border-mx-border rounded">
            PROVENANCE CHAIN
          </span>
          <h1 className="text-4xl sm:text-6xl font-display font-extrabold tracking-tighter text-mx-text">
            Evidence Graph
          </h1>
          <p className="text-sm sm:text-base font-heading text-mx-secondary font-light max-w-3xl">
            A chronological provenance chain of every evidence record — detection, segmentation,
            environmental context, drift hindcast, AIS attribution, and candidate ranking —
            linked to the source incident.
          </p>
        </div>
      </div>

      {/* Incident selector + demo scenarios */}
      <div className="space-y-4 p-4 rounded-xl border border-mx-border/80 bg-mx-bg/60">
        <div className="flex flex-col sm:flex-row sm:items-end gap-4">
          <div className="flex-1 space-y-2">
            <label className="text-[10px] font-mono uppercase tracking-widest text-mx-muted block">
              Incident ledger
            </label>
            <select
              aria-label="Incident ledger"
              value={selectedIncidentId}
              onChange={(e) => setSelectedIncidentId(e.target.value)}
              className="w-full max-w-md px-3 py-2 rounded bg-mx-panel border border-mx-border text-xs font-mono text-mx-text focus:outline-none focus:border-[var(--focus)]"
            >
              {incidents.map((inc) => (
                <option key={inc.id} value={inc.id}>
                  {inc.id}
                  {inc.status_label ? ` — ${inc.status_label}` : ''}
                </option>
              ))}
            </select>
          </div>
          {incidentStatus && (
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono text-mx-muted uppercase">Incident status</span>
              <StatusBadge status={incidentStatus} />
            </div>
          )}
        </div>
        <DemoCaseBar
          navigateTo="/evidence"
          onAfterRun={() => loadIncidentsList()}
        />
      </div>

      {uniqueStatusLabels.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
          <span className="text-mx-muted uppercase tracking-widest">Record status labels</span>
          {uniqueStatusLabels.map((s) => (
            <StatusBadge key={s} status={s} />
          ))}
        </div>
      )}

      {/* Summary Strip */}
      {incident && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
          <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
            <span className="text-[10px] text-mx-muted block uppercase">Incident</span>
            <span className="text-sm font-bold text-mx-text">{incident.id}</span>
          </div>
          <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
            <span className="text-[10px] text-mx-muted block uppercase">Scenes</span>
            <span className="text-lg font-bold text-mx-text">
              {incident.scenes?.length ?? incident.scene_count ?? 0}
            </span>
          </div>
          <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
            <span className="text-[10px] text-mx-muted block uppercase">Slicks</span>
            <span className="text-lg font-bold text-mx-text">
              {incident.slicks?.length ?? incident.slick_count ?? 0}
            </span>
          </div>
          <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
            <span className="text-[10px] text-mx-muted block uppercase">Evidence Types</span>
            <span className="text-lg font-bold text-mx-text">{typeCount}</span>
          </div>
        </div>
      )}

      {/* Run Demo Control */}
      <div className="flex items-center gap-4 p-4 rounded-xl border border-mx-border/80 bg-mx-bg/60">
        <button
          onClick={handleRunDemo}
          disabled={runningDemo}
          className="inline-flex items-center gap-2 px-4 py-2 rounded mx-btn-primary hover:bg-mx-accent text-xs font-heading font-bold uppercase tracking-wider transition-all cursor-pointer disabled:opacity-50"
        >
          {runningDemo ? (
            <RefreshCw className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3.5 h-3.5" />
          )}
          <span>{runningDemo ? 'Running...' : 'Complete Demo Incident'}</span>
        </button>

        {demoResult && !demoResult.error && (
          <div className="flex items-center gap-3 text-xs font-mono">
            {demoResult.conclusion && (
              <span className="px-2 py-0.5 rounded bg-mx-panel border border-mx-border token-ok font-bold">
                {demoResult.conclusion}
              </span>
            )}
            {demoResult.data_quality?.overall && (
              <span className="px-2 py-0.5 rounded bg-mx-panel border border-mx-border token-info font-bold">
                Quality: {demoResult.data_quality.overall}
              </span>
            )}
          </div>
        )}
        {demoResult?.error && (
          <span className="text-xs font-mono token-bad">{demoResult.error}</span>
        )}
      </div>

      {/* Evidence Timeline */}
      {orderedTypes.length > 0 && (
        <div className="space-y-0">
          {orderedTypes.map((type, typeIdx) => {
            const records = grouped[type];
            const style = TYPE_COLORS[type] || TYPE_COLORS.REPORT;
            const Icon = style.icon;
            return (
              <div key={type} className="relative">
                {/* Connector line */}
                {typeIdx < orderedTypes.length - 1 && (
                  <div className="absolute left-[19px] top-[40px] bottom-0 w-px bg-mx-elevated/60" />
                )}

                <div className="flex items-start gap-4 pb-8">
                  {/* Node icon */}
                  <div className={`relative z-10 w-10 h-10 rounded-lg ${style.bg} border ${style.border} flex items-center justify-center shrink-0`}>
                    <Icon className={`w-4 h-4 ${style.text}`} />
                  </div>

                  {/* Content */}
                  <div className="flex-1 space-y-3">
                    <div className="flex items-center gap-3">
                      <span className={`text-xs font-mono font-bold uppercase tracking-wider ${style.text}`}>
                        {type}
                      </span>
                      <span className="text-[10px] font-mono text-mx-muted">
                        {records.length} record{records.length !== 1 ? 's' : ''}
                      </span>
                    </div>

                    <div className="space-y-3">
                      {records.map((rec, ri) => (
                        <div
                          key={ri}
                          className="p-4 rounded-xl border border-mx-border/60 bg-mx-bg/60 space-y-2"
                        >
                          <div className="flex items-center justify-between gap-3">
                            <span className="text-xs font-mono font-bold text-mx-text">{rec.title}</span>
                            <StatusBadge status={rec.status_label || 'UNKNOWN'} />
                          </div>
                          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-[11px] font-mono">
                            {rec.confidence != null && (
                              <div>
                                <span className="text-mx-muted block text-[10px]">CONFIDENCE</span>
                                <span className="text-mx-text font-bold">
                                  {(rec.confidence * 100).toFixed(1)}%
                                </span>
                              </div>
                            )}
                            <div>
                              <span className="text-mx-muted block text-[10px]">SOURCE</span>
                              <span className="text-mx-secondary">{rec.source || 'N/A'}</span>
                            </div>
                            {rec.provenance?.source_version != null && (
                              <div>
                                <span className="text-mx-muted block text-[10px]">PROVENANCE</span>
                                <span className="text-mx-secondary line-clamp-2">
                                  {String(rec.provenance.source_version)}
                                </span>
                              </div>
                            )}
                            {rec.timestamp && (
                              <div>
                                <span className="text-mx-muted block text-[10px]">TIMESTAMP</span>
                                <span className="text-mx-secondary">
                                  {new Date(rec.timestamp).toUTCString().slice(0, 25)}
                                </span>
                              </div>
                            )}
                            <div>
                              <span className="text-mx-muted block text-[10px]">SUMMARY</span>
                              <span className="text-mx-secondary line-clamp-2">{rec.summary || 'N/A'}</span>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {evidenceRecords.length === 0 && (
        <div className="p-8 text-center text-xs font-mono text-mx-muted bg-mx-bg/40 rounded-xl border border-mx-border">
          No evidence records available for this incident.
        </div>
      )}

      {/* Honesty Footer */}
      <div className="pt-6 border-t border-mx-border/80">
        <p className="text-[11px] font-mono text-mx-muted italic max-w-3xl">
          This provenance chain is constructed from immutable evidence records stored in the incident ledger.
          Each entry carries its own source, confidence, and temporal metadata — no evidence is fabricated or post-hoc inserted.
        </p>
      </div>
    </div>
  );
};
