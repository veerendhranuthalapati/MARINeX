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
import { Incident, Investigation, OilSlick } from '../types';
import { useMarinexStore } from '../store/useMarinexStore';
import { cn } from '../utils/cn';

export const DashboardPage: React.FC = () => {
  const { incidentStatus } = useMarinexStore();
  const [apiOk, setApiOk] = useState<boolean | null>(null);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [investigations, setInvestigations] = useState<Investigation[]>([]);
  const [slickCount, setSlickCount] = useState(0);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [health, rawIncidents, invs, slicks] = await Promise.all([
        MarineXApi.checkHealth().then(() => true).catch(() => false),
        MarineXApi.getIncidents().catch(() => [] as Incident[]),
        MarineXApi.getInvestigations().catch(() => [] as Investigation[]),
        MarineXApi.getSlicks().catch(() => [] as OilSlick[]),
      ]);
      setApiOk(health);
      let list = rawIncidents;
      if (!list.length) {
        await MarineXApi.runDemoPipeline().catch(() => undefined);
        list = await MarineXApi.getIncidents().catch(() => []);
      }
      setIncidents(list);
      setInvestigations(invs);
      setSlickCount(slicks.length);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const metrics = useMemo(
    () => [
      { label: 'Open investigations', value: investigations.length || incidents.length },
      { label: 'Detections tracked', value: slickCount },
      { label: 'Platform status', value: apiOk ? 'Operational' : apiOk === false ? 'Degraded' : '—' },
      { label: 'Incident priority', value: incidentStatus },
    ],
    [investigations.length, incidents.length, slickCount, apiOk, incidentStatus]
  );

  const quickLinks = [
    { to: '/investigations', label: 'Investigations', desc: 'Search and open case dossiers', icon: FolderSearch },
    { to: '/detection', label: 'Detection', desc: 'SAR imagery and segmentation', icon: ScanSearch },
    { to: '/intelligence/drift', label: 'Drift analysis', desc: 'Hindcast trajectories and origin', icon: Wind },
    { to: '/evidence', label: 'Evidence', desc: 'Ledger, provenance, and reports', icon: FileStack },
  ];

  return (
    <div className="space-y-10 max-w-5xl">
      <header className="space-y-2">
        <p className="text-[11px] font-mono uppercase tracking-widest text-mx-muted">Command centre</p>
        <h1 className="text-3xl font-heading font-semibold text-mx-text tracking-tight">
          Maritime intelligence overview
        </h1>
        <p className="text-sm text-mx-secondary max-w-2xl">
          A concise read on system health, active investigations, and where to continue analysis. Open a dedicated
          workspace when you need maps, SAR, or attribution detail.
        </p>
      </header>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {metrics.map((m) => (
          <div key={m.label} className="mx-card">
            <p className="text-[10px] font-mono uppercase tracking-wider text-mx-muted">{m.label}</p>
            <p className="mt-2 text-xl font-heading font-semibold text-mx-text tabular-nums">
              {loading ? '…' : m.value}
            </p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-heading font-semibold text-mx-text">Recent investigations</h2>
            <Link to="/investigations" className="text-xs text-mx-primary hover:underline">
              View all
            </Link>
          </div>
          <RecentInvestigationsList loading={loading} investigations={investigations} incidents={incidents} />
        </section>

        <section className="space-y-4">
          <h2 className="text-sm font-heading font-semibold text-mx-text">Quick access</h2>
          <div className="space-y-2">
            {quickLinks.map((q) => {
              const Icon = q.icon;
              return (
                <Link
                  key={q.to}
                  to={q.to}
                  className="flex items-center gap-3 p-4 rounded-lg border border-mx-border bg-mx-surface hover:bg-mx-panel transition-colors group"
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
      </div>

      <section className="mx-panel p-5">
        <div className="flex items-start gap-3">
          <Activity className="w-4 h-4 text-mx-primary mt-0.5" />
          <div className="space-y-1 text-sm">
            <p className="font-medium text-mx-text">Recent activity</p>
            <p className="text-mx-muted text-xs font-mono">
              {loading
                ? 'Loading pipeline state…'
                : apiOk
                  ? `Last sync: ${new Date().toISOString().slice(0, 19)}Z · ${incidents.length} incident record(s) on API`
                  : 'Backend unreachable — start the FastAPI service on port 8000.'}
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};

function RecentInvestigationsList({
  loading,
  investigations,
  incidents,
}: {
  loading: boolean;
  investigations: Investigation[];
  incidents: Incident[];
}) {
  if (loading) {
    return <p className="text-sm text-mx-muted font-mono">Loading…</p>;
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
    return (
      <p className="text-sm text-mx-muted">
        No investigations yet. Use <span className="text-mx-sand">Run pipeline</span> in the header to seed demo data.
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
            <span
              className={cn(
                'text-[10px] font-mono uppercase px-2 py-0.5 rounded border shrink-0',
                row.status?.toLowerCase().includes('open') || row.status === 'CRITICAL'
                  ? 'border-mx-borderActive text-mx-primary'
                  : 'border-mx-border text-mx-muted'
              )}
            >
              {row.status}
            </span>
          </Link>
        </li>
      ))}
    </ul>
  );
}
