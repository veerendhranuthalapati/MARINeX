import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Search, RefreshCw } from 'lucide-react';
import { MarineXApi } from '../services/api';
import { Incident, Investigation } from '../types';
import { cn } from '../utils/cn';

type Row = {
  id: string;
  title: string;
  status: string;
  detectionRef: string;
  location: string;
  updated: string;
};

export const InvestigationsListPage: React.FC = () => {
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [rows, setRows] = useState<Row[]>([]);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      let incidents = await MarineXApi.getIncidents().catch(() => [] as Incident[]);
      if (!incidents.length) {
        await MarineXApi.runDemoPipeline().catch(() => undefined);
        incidents = await MarineXApi.getIncidents().catch(() => []);
      }
      const invs = await MarineXApi.getInvestigations().catch(() => [] as Investigation[]);
      const bySlick = new Map(invs.map((i) => [i.slick_id, i]));

      const merged: Row[] =
        invs.length > 0
          ? invs.map((inv) => {
              const inc = incidents.find((x) => x.slicks?.some((s) => s.id === inv.slick_id));
              const centroid = inv.slick?.centroid ?? inc?.centroid;
              const loc =
                centroid && centroid.length >= 2
                  ? `${centroid[1].toFixed(2)}°N, ${centroid[0].toFixed(2)}°E`
                  : 'Location not georeferenced';
              return {
                id: inv.id,
                title: inv.name,
                status: inv.status,
                detectionRef: inv.slick_id,
                location: loc,
                updated: inv.updated_at ?? inv.created_at,
              };
            })
          : incidents.map((inc) => {
              const slickId = inc.slicks?.[0]?.id ?? '—';
              const inv = bySlick.get(slickId);
              const centroid = inc.centroid;
              const loc =
                centroid && centroid.length >= 2
                  ? `${centroid[1].toFixed(2)}°N, ${centroid[0].toFixed(2)}°E`
                  : 'Location not georeferenced';
              return {
                id: inv?.id ?? inc.id,
                title: inc.title,
                status: inc.status,
                detectionRef: slickId,
                location: loc,
                updated: inc.updated_at ?? inc.detection_time ?? inc.created_at ?? '',
              };
            });

      setRows(merged);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => {
      if (statusFilter !== 'all' && r.status.toLowerCase() !== statusFilter.toLowerCase()) return false;
      if (!q) return true;
      return (
        r.title.toLowerCase().includes(q) ||
        r.detectionRef.toLowerCase().includes(q) ||
        r.id.toLowerCase().includes(q)
      );
    });
  }, [rows, query, statusFilter]);

  const statuses = useMemo(() => {
    const set = new Set(rows.map((r) => r.status));
    return ['all', ...Array.from(set)];
  }, [rows]);

  return (
    <div className="space-y-8 max-w-5xl">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-widest text-mx-muted">Investigations</p>
          <h1 className="text-2xl font-heading font-semibold text-mx-text">Case listing</h1>
          <p className="text-sm text-mx-secondary mt-1">Search, filter, and open a dedicated investigation workspace.</p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="mx-btn-ghost self-start"
          disabled={loading}
        >
          <RefreshCw className={cn('w-3.5 h-3.5', loading && 'animate-spin')} />
          Refresh
        </button>
      </header>

      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-mx-muted" />
          <input
            className="mx-input pl-9"
            placeholder="Search by name, ID, or detection ref…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <select
          className="mx-input sm:w-48"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
        >
          {statuses.map((s) => (
            <option key={s} value={s}>
              {s === 'all' ? 'All statuses' : s}
            </option>
          ))}
        </select>
      </div>

      <div className="rounded-lg border border-mx-border overflow-hidden bg-mx-surface">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-[10px] font-mono uppercase tracking-wider text-mx-muted border-b border-mx-border">
              <th className="px-4 py-3 font-normal">Investigation</th>
              <th className="px-4 py-3 font-normal hidden md:table-cell">Detection</th>
              <th className="px-4 py-3 font-normal hidden lg:table-cell">Location</th>
              <th className="px-4 py-3 font-normal">Status</th>
              <th className="px-4 py-3 font-normal hidden sm:table-cell">Updated</th>
              <th className="px-4 py-3 font-normal" />
            </tr>
          </thead>
          <tbody className="divide-y divide-mx-border">
            {loading && (
              <tr>
                <td colSpan={6} className="px-4 py-8 text-center text-mx-muted font-mono text-xs">
                  Loading…
                </td>
              </tr>
            )}
            {!loading && filtered.length === 0 && (
              <tr>
                <td colSpan={6} className="px-4 py-8 text-center text-mx-muted text-sm">
                  No investigations match your filters.
                </td>
              </tr>
            )}
            {filtered.map((row) => (
              <tr key={row.id} className="hover:bg-mx-panel/60">
                <td className="px-4 py-3">
                  <p className="text-mx-text font-medium">{row.title}</p>
                  <p className="text-[10px] font-mono text-mx-muted mt-0.5">{row.id}</p>
                </td>
                <td className="px-4 py-3 hidden md:table-cell font-mono text-xs text-mx-secondary">{row.detectionRef}</td>
                <td className="px-4 py-3 hidden lg:table-cell text-xs text-mx-muted">{row.location}</td>
                <td className="px-4 py-3">
                  <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded border border-mx-border text-mx-sand">
                    {row.status}
                  </span>
                </td>
                <td className="px-4 py-3 hidden sm:table-cell text-xs font-mono text-mx-muted">
                  {row.updated ? new Date(row.updated).toLocaleString() : '—'}
                </td>
                <td className="px-4 py-3 text-right">
                  <Link
                    to={`/investigations/${encodeURIComponent(row.detectionRef !== '—' ? row.detectionRef : row.id)}`}
                    className="text-xs text-mx-primary hover:underline"
                  >
                    Open
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
