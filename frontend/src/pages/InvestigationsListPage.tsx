import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, FolderSearch, RefreshCw, Search } from 'lucide-react';
import { MarineXApi } from '../services/api';
import { Incident, Investigation } from '../types';
import { cn } from '../utils/cn';
import { isDemoScenario, loadDemoSlickIds } from '../utils/demoRecords';
import { HonestyBadge } from '../components/ui/HonestyBadge';
import '../styles/workspace-pages.css';

type Row = {
  id: string;
  title: string;
  status: string;
  detectionRef: string;
  location: string;
  updated: string;
  demo: boolean;
};

export const InvestigationsListPage: React.FC = () => {
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [rows, setRows] = useState<Row[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const [incidentResult, investigationResult] = await Promise.allSettled([MarineXApi.getIncidents(), MarineXApi.getInvestigations()]);
      const incidents: Incident[] = incidentResult.status === 'fulfilled' ? incidentResult.value : [];
      const invs: Investigation[] = investigationResult.status === 'fulfilled' ? investigationResult.value : [];
      if (incidentResult.status === 'rejected' || investigationResult.status === 'rejected') setLoadError('Some case information is unavailable. The list may be incomplete; refresh to try again.');
      const demoSlickIds = await loadDemoSlickIds(incidents);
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
                demo: demoSlickIds.has(inv.slick_id) || isDemoScenario(inc?.scenario),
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
                demo: isDemoScenario(inc.scenario) || demoSlickIds.has(slickId),
              };
            });

      setRows(merged);
    } catch {
      setLoadError('Case information could not be loaded. Refresh to try again.');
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

  const demoCount = rows.filter((row) => row.demo).length;
  const storedCount = rows.length - demoCount;
  const hasRealInvestigation = storedCount > 0;

  return (
    <div className="wx-page">
      <header className="wx-hero">
        <div>
          <p className="wx-kicker">Investigations</p>
          <h1>Case board</h1>
          <p className="wx-lead">Open a stored case, or review a demo record labeled DEMO_DATA.</p>
          {!loading && !loadError && !hasRealInvestigation && (
            <p className="wx-note">
              No real investigation is stored. Golden Ray has no slick-attribution run. Demo records, if present, are labeled DEMO_DATA.
            </p>
          )}
        </div>
        <button type="button" onClick={() => void load()} className="wx-ghost" disabled={loading}>
          <RefreshCw className={cn('w-3.5 h-3.5', loading && 'animate-spin')} />
          Refresh
        </button>
      </header>
      {loadError && <div role="alert" className="workspace-inline-alert">{loadError}</div>}

      <div className="wx-metrics">
        <article>
          <span>Listed cases</span>
          <strong>{loading || loadError ? '—' : rows.length}</strong>
        </article>
        <article>
          <span>Stored</span>
          <strong>{loading || loadError ? '—' : storedCount}</strong>
        </article>
        <article>
          <span>Demo records</span>
          <strong>{loading || loadError ? '—' : demoCount}</strong>
        </article>
        <article>
          <span>Visible now</span>
          <strong>{loading || loadError ? '—' : filtered.length}</strong>
        </article>
      </div>

      <div className="wx-toolbar">
        <label className="wx-search">
          <Search size={16} />
          <input
            aria-label="Search cases"
            placeholder="Search by name, ID, or detection ref…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <select aria-label="Filter cases by status" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          {statuses.map((s) => (
            <option key={s} value={s}>
              {s === 'all' ? 'All statuses' : s}
            </option>
          ))}
        </select>
      </div>

      <section className="wx-board" aria-live="polite">
        {loading && <p className="wx-empty">Loading cases…</p>}
        {!loading && !loadError && filtered.length === 0 && (
          <div className="workspace-guidance">
            <div className="workspace-guidance-icon"><FolderSearch size={22} /></div>
            <div><span className="workspace-guidance-kicker">CASE BOARD</span><h2>{rows.length ? 'No cases match your filters.' : 'Your case board is ready.'}</h2>
              <p>{rows.length ? 'Try another search term or status to see more cases.' : 'When an investigation is available, its record and evidence will appear here. Explore satellite scenes or open the detection workspace to get started.'}</p>
              {!rows.length && <div className="workspace-guidance-links"><Link to="/satellite-discovery">Explore satellite scenes <ArrowUpRight size={14} /></Link><Link to="/detection">Open detection <ArrowUpRight size={14} /></Link></div>}
            </div>
          </div>
        )}
        {filtered.map((row) => (
          <article key={row.id} className={`wx-case${row.demo ? ' is-demo-card' : ''}`}>
            <div className="wx-case-main">
              <p className="wx-case-id">{row.id}</p>
              <h2>{row.title}</h2>
              <dl>
                <div>
                  <dt>Detection</dt>
                  <dd>{row.detectionRef}</dd>
                </div>
                <div>
                  <dt>Location</dt>
                  <dd>{row.location}</dd>
                </div>
                <div>
                  <dt>Updated</dt>
                  <dd>{row.updated ? new Date(row.updated).toLocaleString() : '—'}</dd>
                </div>
              </dl>
            </div>
            <div className="wx-case-side">
              <HonestyBadge kind={row.demo ? 'DEMO' : 'REAL'} />
              <span className="wx-pill is-status">{row.status}</span>
              <Link
                to={`/investigations/${encodeURIComponent(row.detectionRef !== '—' ? row.detectionRef : row.id)}`}
                className="wx-open"
              >
                Open case <ArrowUpRight size={15} />
              </Link>
            </div>
          </article>
        ))}
      </section>
    </div>
  );
};
