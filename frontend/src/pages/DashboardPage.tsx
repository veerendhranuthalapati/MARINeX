import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  FolderSearch,
  ScanSearch,
  Wind,
  FileStack,
  ArrowRight,
  Activity,
} from 'lucide-react';
import { MarineXApi } from '../services/api';
import { Incident, Investigation, OilSlick, SatelliteScene } from '../types';
import { cn } from '../utils/cn';
import { isDemoScenario, loadDemoSlickIds } from '../utils/demoRecords';
import { HonestyBadge } from '../components/ui/HonestyBadge';
import { PipelineStepper, type PipelineStep } from '../components/overview/PipelineStepper';
import { OverviewMapCard } from '../components/overview/OverviewMapCard';
import { MapWorkbench } from '../components/map/MapWorkbench';
import { PIPELINE_EVENT } from '../config/theme';
import { useMarinexStore } from '../store/useMarinexStore';
import './overview-workspace.css';

export const DashboardPage: React.FC = () => {
  const { mapLayers, toggleMapLayer } = useMarinexStore();
  const [imageryEnabled, setImageryEnabled] = useState(true);
  const [apiOk, setApiOk] = useState<boolean | null>(null);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [investigations, setInvestigations] = useState<Investigation[]>([]);
  const [slicks, setSlicks] = useState<OilSlick[]>([]);
  const [scenes, setScenes] = useState<SatelliteScene[]>([]);
  const [vesselCount, setVesselCount] = useState<number | null>(null);
  const [driftReady, setDriftReady] = useState<boolean | null>(null);
  const [evidenceReady, setEvidenceReady] = useState<boolean | null>(null);
  const [demoSlickIds, setDemoSlickIds] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(true);
  const [lastSync, setLastSync] = useState<string | null>(null);
  const [available, setAvailable] = useState({ incidents: false, investigations: false, slicks: false, scenes: false });

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [health, rawIncidents, invs, rawSlicks, rawScenes, vessels] = await Promise.all([
        MarineXApi.checkHealth().then(() => true).catch(() => false),
        MarineXApi.getIncidents().catch(() => null),
        MarineXApi.getInvestigations().catch(() => null),
        MarineXApi.getSlicks().catch(() => null),
        MarineXApi.getScenes().catch(() => null),
        MarineXApi.getVessels().catch(() => null),
      ]);
      setApiOk(health);
      setAvailable({
        incidents: rawIncidents !== null,
        investigations: invs !== null,
        slicks: rawSlicks !== null,
        scenes: rawScenes !== null,
      });
      const nextIncidents = rawIncidents ?? [];
      const nextSlicks = rawSlicks ?? [];
      setIncidents(nextIncidents);
      setInvestigations(invs ?? []);
      setSlicks(nextSlicks);
      setScenes(rawScenes ?? []);
      setVesselCount(vessels ? vessels.length : null);
      if (health) setLastSync(new Date().toISOString());
      setDemoSlickIds(await loadDemoSlickIds(nextIncidents));

      const firstIncident = nextIncidents[0];
      const firstSlick = nextSlicks[0];
      if (firstSlick) {
        try {
          await MarineXApi.getDriftSimulation(firstSlick.id);
          setDriftReady(true);
        } catch {
          setDriftReady(false);
        }
      } else {
        setDriftReady(false);
      }
      if (firstIncident) {
        try {
          const evidence = await MarineXApi.getIncidentEvidence(firstIncident.id);
          setEvidenceReady(Array.isArray(evidence) ? evidence.length > 0 : Boolean(evidence));
        } catch {
          setEvidenceReady(false);
        }
      } else {
        setEvidenceReady(false);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const realIncidents = useMemo(
    () => incidents.filter((incident) => !isDemoScenario(incident.scenario)),
    [incidents]
  );
  const realInvestigations = useMemo(
    () => investigations.filter((investigation) => !demoSlickIds.has(investigation.slick_id)),
    [investigations, demoSlickIds]
  );
  const demoInvestigations = useMemo(
    () => investigations.filter((investigation) => demoSlickIds.has(investigation.slick_id)),
    [investigations, demoSlickIds]
  );
  const realSlickCount = Math.max(0, slicks.length - demoSlickIds.size);

  const steps: PipelineStep[] = [
    {
      id: 'discover',
      label: 'Discover',
      to: '/satellite-discovery',
      state: !available.scenes ? 'needs-input' : scenes.length > 0 ? 'done' : 'not-run',
      detail: !available.scenes ? 'Scene list unavailable' : scenes.length > 0 ? `${scenes.length} stored scene(s)` : 'No scenes stored',
    },
    {
      id: 'detect',
      label: 'Detect',
      to: '/detection',
      state: !available.slicks ? 'needs-input' : slicks.length > 0 ? 'done' : 'not-run',
      detail: !available.slicks
        ? 'Detection list unavailable'
        : slicks.length === 0
          ? 'No detections yet'
          : realSlickCount === 0
            ? `${slicks.length} labeled demo slick(s)`
            : `${slicks.length} stored slick(s)`,
    },
    {
      id: 'drift',
      label: 'Drift',
      to: '/intelligence/drift',
      state: driftReady ? 'done' : slicks.length === 0 ? 'needs-input' : 'not-run',
      detail: !available.slicks ? 'Detection list unavailable' : driftReady ? 'Stored drift result' : slicks.length === 0 ? 'Needs a detection' : 'No drift result stored',
    },
    {
      id: 'ais',
      label: 'AIS',
      to: '/intelligence/ais',
      state: vesselCount === null ? 'needs-input' : vesselCount > 0 ? 'done' : 'not-run',
      detail: vesselCount === null ? 'Vessel list unavailable' : vesselCount > 0 ? `${vesselCount} stored vessel(s)` : 'No vessels stored',
    },
    {
      id: 'attribute',
      label: 'Attribute',
      to: '/intelligence/attribution',
      state: !available.investigations ? 'needs-input' : investigations.length > 0 ? 'done' : 'not-run',
      detail: !available.investigations
        ? 'Investigation list unavailable'
        : investigations.length === 0
          ? 'No attribution run stored'
          : realInvestigations.length === 0
            ? `${investigations.length} labeled demo case(s)`
            : `${investigations.length} stored case(s)`,
    },
    {
      id: 'evidence',
      label: 'Evidence',
      to: '/evidence',
      state: evidenceReady ? 'done' : incidents.length === 0 ? 'needs-input' : 'not-run',
      detail: !available.incidents ? 'Incident list unavailable' : evidenceReady ? 'Evidence records stored' : incidents.length === 0 ? 'Needs an incident' : 'No evidence records stored',
    },
  ];

  const quickLinks = [
    { to: '/investigations', label: 'Investigations', desc: 'Search and open case dossiers', icon: FolderSearch },
    { to: '/detection', label: 'Detection', desc: 'SAR imagery and segmentation', icon: ScanSearch },
    { to: '/intelligence/drift', label: 'Drift analysis', desc: 'Hindcast trajectories and origin', icon: Wind },
    { to: '/evidence', label: 'Evidence', desc: 'Ledger, provenance, and reports', icon: FileStack },
  ];

  return (
    <MapWorkbench title="Overview and map settings" map={<OverviewMapCard scenes={scenes} slicks={slicks} loading={loading} scenesAvailable={available.scenes} slicksAvailable={available.slicks} demoSlickIds={demoSlickIds} imageryEnabled={imageryEnabled} onImageryChange={setImageryEnabled} />}>
      <div className="workspace-overview overview-side">
      <header className="overview-side-header">
        <p className="overview-side-kicker">MARINeX / COMMAND CENTRE</p>
        <h1>Maritime overview<span>.</span></h1>
        <p>Explore your area of interest and continue your analysis.</p>
      </header>

      <section className="overview-side-section" aria-label="Platform summary"><div className="overview-side-section-heading"><h2>At a glance</h2><span>LIVE WORKSPACE</span></div>
      <div className="overview-metrics-grid">
        <MetricCard
          label="Open investigations"
          loading={loading}
          empty={!available.investigations ? 'Investigation data is unavailable.' : realInvestigations.length === 0 ? 'No real investigations yet' : null}
          value={available.investigations ? String(realInvestigations.length) : '—'}
          action={realInvestigations.length === 0 ? { to: '/investigations', label: 'Open investigations' } : undefined}
        />
        <MetricCard
          label="Detections tracked"
          loading={loading}
          empty={!available.slicks ? 'Detection data is unavailable.' : realSlickCount === 0 ? 'No detections yet' : null}
          value={available.slicks ? String(realSlickCount) : '—'}
          action={realSlickCount === 0 ? { run: true, label: 'Run pipeline' } : undefined}
        />
        <MetricCard
          label="Platform status"
          loading={loading}
          empty={apiOk === false ? 'Backend unreachable' : null}
          value={apiOk ? 'Operational' : apiOk === false ? 'Degraded' : '—'}
        />
        <MetricCard
          label="Incident priority"
          loading={loading}
          empty={!available.incidents ? 'Incident data is unavailable.' : realIncidents.length === 0 ? 'No real incidents yet' : null}
          value={['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].find((p) => realIncidents.some((incident) => incident.priority_level?.toUpperCase() === p)) ?? '—'}
          action={realIncidents.length === 0 ? { to: '/detection', label: 'Open Detection' } : undefined}
        />
      </div>
      </section>

      <section className="overview-side-section overview-layer-settings" aria-label="Map settings">
        <div className="overview-side-section-heading"><h2>Map layers</h2><span>DISPLAY</span></div>
        <label><span><strong>Satellite context imagery</strong><small>{import.meta.env.VITE_ARCGIS_API_KEY?.trim() ? 'Esri World Imagery, with NASA fallback' : 'NASA fallback · ArcGIS key needed for Esri'}</small></span><input type="checkbox" checked={imageryEnabled} onChange={(event) => setImageryEnabled(event.target.checked)} /></label>
        <label><span><strong>Stored slick geometries</strong><small>Georeferenced scenes only</small></span><input type="checkbox" checked={mapLayers.observedSlicks} onChange={() => toggleMapLayer('observedSlicks')} /></label>
        <label><span><strong>NASA GIBS context</strong><small>Context imagery, not SAR</small></span><input type="checkbox" checked={mapLayers.nasaGibsOverlay} onChange={() => toggleMapLayer('nasaGibsOverlay')} /></label>
        <p>Additional layer controls are available on the map.</p>
      </section>

      <section className="overview-side-section"><div className="overview-side-section-heading"><h2>Analysis workflow</h2><span>STAGES</span></div>
        {loading ? <div className="wx-skeleton" style={{ height: 72 }} /> : <PipelineStepper steps={steps} />}
      </section>

        <section className="overview-side-section space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-heading font-semibold text-mx-text">Recent investigations</h2>
            <Link to="/investigations" className="text-xs hover:underline">
              View all
            </Link>
          </div>
          {(!loading && !available.investigations && !available.incidents) ? <p className="text-sm text-mx-muted">Investigation data is unavailable.</p> : <RecentInvestigationsList loading={loading} investigations={realInvestigations} incidents={realIncidents} />}
          {!loading && demoInvestigations.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs text-mx-muted">Labeled demo records. These are not a real spill investigation.</p>
              <RecentInvestigationsList loading={false} investigations={demoInvestigations} incidents={[]} demo />
            </div>
          )}
        </section>

        <section className="overview-side-section space-y-4">
          <h2 className="text-sm font-heading font-semibold text-mx-text">Quick access</h2>
          <div className="space-y-2">
            {quickLinks.map((q) => {
              const Icon = q.icon;
              return (
                <Link
                  key={q.to}
                  to={q.to}
                  className="overview-quick-link flex items-center gap-3 p-4 rounded-xl border border-mx-border bg-mx-surface hover:bg-mx-panel transition-colors group"
                >
                  <div className="p-2 rounded-md bg-mx-panel text-mx-primary">
                    <Icon className="w-4 h-4" />
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-mx-text">{q.label}</p>
                    <p className="text-xs text-mx-muted truncate">{q.desc}</p>
                  </div>
                  <ArrowRight className="w-4 h-4 text-mx-muted group-hover:text-mx-primary" />
                </Link>
              );
            })}
          </div>
        </section>
      <section className="overview-side-section overview-activity">
        <div className="flex items-start gap-3">
          <Activity className="w-4 h-4 mt-0.5" />
          <div className="space-y-1 text-sm">
            <p className="font-medium text-mx-text">Recent activity</p>
            <p className="text-mx-muted text-xs font-mono">
              {loading
                ? 'Loading pipeline state…'
                : apiOk
                  ? `Last sync: ${lastSync ? `${lastSync.slice(0, 19)}Z` : '—'} · ${realIncidents.length} real incident record(s), ${incidents.length - realIncidents.length} demo record(s)`
                  : 'Backend unreachable — check the local service connection.'}
            </p>
          </div>
        </div>
      </section>
      </div>
    </MapWorkbench>
  );
};

function MetricCard({
  label,
  loading,
  empty,
  value,
  action,
}: {
  label: string;
  loading: boolean;
  empty: string | null;
  value: string;
  action?: { to?: string; run?: boolean; label: string };
}) {
  return (
    <div className="mx-card overview-metric">
      <p className="text-[10px] font-mono uppercase tracking-wider text-mx-muted">{label}</p>
      {loading ? (
        <div className="wx-skeleton mt-3" style={{ height: 28 }} />
      ) : empty ? (
        <div className="mt-2 space-y-2">
          <HonestyBadge kind="NOT RUN" />
          <p className="text-sm text-mx-text">{empty}</p>
          {action?.run && (
            <button type="button" className="mx-btn-ghost" onClick={() => window.dispatchEvent(new Event(PIPELINE_EVENT))}>
              {action.label}
            </button>
          )}
          {action?.to && (
            <Link to={action.to} className="text-xs underline">
              {action.label}
            </Link>
          )}
        </div>
      ) : (
        <p className="mt-2 text-xl font-heading font-semibold text-mx-text tabular-nums">{value}</p>
      )}
    </div>
  );
}

function RecentInvestigationsList({
  loading,
  investigations,
  incidents,
  demo = false,
}: {
  loading: boolean;
  investigations: Investigation[];
  incidents: Incident[];
  demo?: boolean;
}) {
  if (loading) {
    return <div className="wx-skeleton" style={{ height: 88 }} />;
  }
  const rows =
    investigations.length > 0
      ? investigations.slice(0, 5).map((inv) => ({
          id: inv.slick_id,
          title: inv.name,
          status: inv.status,
          ref: inv.slick_id,
          updated: inv.updated_at ?? inv.created_at,
        }))
      : incidents.slice(0, 5).map((inc) => ({
          id: inc.id,
          title: inc.title,
          status: inc.status,
          ref: inc.slicks?.[0]?.id ?? '—',
          updated: inc.detection_time ?? inc.incident_time ?? '',
        }));

  if (!rows.length) {
    if (demo) return null;
    return (
      <p className="text-sm text-mx-muted">
        No real investigation is stored. An empty list is not a completed attribution. Golden Ray has no slick-attribution run. The header can still start a labeled demo.
      </p>
    );
  }

  return (
    <ul className="divide-y divide-mx-border rounded-lg border border-mx-border bg-mx-surface">
      {rows.map((row) => (
        <li key={row.id}>
          <Link
            to={`/investigations/${encodeURIComponent(row.id)}`}
            className="flex items-center justify-between gap-4 px-4 py-3 hover:bg-mx-panel transition-colors"
          >
            <div className="min-w-0">
              <p className="text-sm text-mx-text truncate">{row.title}</p>
              <p className="text-[10px] font-mono text-mx-muted mt-0.5">
                {row.ref} · {row.updated ? new Date(row.updated).toLocaleString() : '—'}
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <HonestyBadge kind={demo ? 'DEMO' : 'REAL'} />
              <span
                className={cn(
                  'text-[10px] font-mono uppercase px-2 py-0.5 rounded border',
                  row.status?.toLowerCase().includes('open') || row.status === 'CRITICAL'
                    ? 'border-mx-borderActive text-mx-text'
                    : 'border-mx-border text-mx-muted'
                )}
              >
                {row.status}
              </span>
            </div>
          </Link>
        </li>
      ))}
    </ul>
  );
}
