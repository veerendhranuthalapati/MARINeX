import React, { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, CircleDashed, ExternalLink, KeyRound, Link2, Unplug, Database, ArrowUpRight } from 'lucide-react';
import { MarineXApi } from '../services/api';
import { describeSource, SOURCE_GROUP_ORDER, type SourceTone } from '../utils/sourceStatus';

const TONE_ICON: Record<SourceTone, React.ReactNode> = {
  ready: <CheckCircle2 size={13} />,
  auth: <KeyRound size={13} />,
  link: <Link2 size={13} />,
  unchecked: <CircleDashed size={13} />,
  error: <Unplug size={13} />,
  unavailable: <Unplug size={13} />,
  access: <KeyRound size={13} />,
};

export const ResearchDataSourcesPage: React.FC = () => {
  const [sources, setSources] = useState<any[]>([]);
  const [links, setLinks] = useState<Record<string, any>>({});
  const [auth, setAuth] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [probed, setProbed] = useState(false);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [checkedAt, setCheckedAt] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [sourcesUnavailable, setSourcesUnavailable] = useState(false);

  const load = async (probe = false) => {
    setLoading(true);
    setError(null);
    const started = performance.now();
    const [src, lnk, st] = await Promise.allSettled([
      MarineXApi.getEarthdataSources(probe),
      MarineXApi.getResearchLinks(),
      MarineXApi.getEarthdataAuthStatus(),
    ]);
    if (src.status === 'fulfilled') {
      const next = src.value.sources || [];
      setSources(next);
      setSourcesUnavailable(false);
      setSelectedId((current) => (current && next.some((row: any) => row.source_id === current) ? current : null) ?? next.find((row: any) => describeSource(row, probe).group === 'Needs authentication')?.source_id ?? next[0]?.source_id ?? null);
    } else {
      setSourcesUnavailable(true);
    }
    if (lnk.status === 'fulfilled') setLinks(lnk.value);
    if (st.status === 'fulfilled') setAuth(st.value);
    else setAuth(null);
    if ([src, lnk, st].some((result) => result.status === 'rejected')) {
      setError('Some source information could not be loaded. Check the backend connection and retry.');
    }
    if (probe) {
      setProbed(true);
      setLatencyMs(Math.round(performance.now() - started));
      setCheckedAt(new Date().toISOString());
    }
    setLoading(false);
  };

  useEffect(() => {
    void load(false);
  }, []);

  const grouped = useMemo(() => {
    const buckets = new Map<string, any[]>();
    for (const source of sources) {
      const view = describeSource(source, probed);
      const list = buckets.get(view.group) ?? [];
      list.push(source);
      buckets.set(view.group, list);
    }
    return SOURCE_GROUP_ORDER.filter((group) => buckets.has(group)).map((group) => ({
      group,
      rows: buckets.get(group) ?? [],
    }));
  }, [sources, probed]);

  const selected = sources.find((source) => source.source_id === selectedId) ?? null;
  const selectedView = selected ? describeSource(selected, probed) : null;

  return (
    <div className="research-page space-y-6">
      <header className="research-header">
        <div>
        <p className="text-[11px] font-mono uppercase tracking-widest text-mx-muted">Research & data sources</p>
        <h1 className="text-2xl font-heading font-semibold text-mx-text">External integrations</h1>
        <p className="text-sm text-mx-secondary mt-1">
          Connectivity health, citations, and external analysis tools. Earthdata auth:{' '}
          <span className="font-mono">
            {auth === null ? 'not loaded' : auth.auth_configured ? 'configured' : 'not configured'}
          </span>
        </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="mx-btn-ghost" disabled={loading} onClick={() => void load(true)}>
            {loading && probed ? 'Checking…' : 'Check connectivity'}
          </button>
          <button type="button" className="mx-btn-ghost" disabled={loading} onClick={() => void load(true)}>
            {loading ? 'Checking…' : 'Check all'}
          </button>
        </div>
      </header>
      <div className="research-summary" aria-label="Source summary">
        <div><span>CATALOGUED SOURCES</span><strong>{sourcesUnavailable || (loading && !sources.length) ? '—' : sources.length}</strong><small>Listed integrations</small></div>
        <div><span>EARTHDATA ACCESS</span><strong>{auth === null ? 'Unknown' : auth.auth_configured ? 'Configured' : 'Not configured'}</strong><small>Server-side credentials</small></div>
        <div><span>CONNECTIVITY</span><strong>{probed ? 'Check attempted' : 'Not checked'}</strong><small>{probed && checkedAt ? new Date(checkedAt).toLocaleString() : 'Run a check for live status'}</small></div>
      </div>
        {probed && (
          <p className="text-xs text-mx-muted mt-2">
            Last check {checkedAt ? new Date(checkedAt).toLocaleString() : '—'}
            {latencyMs !== null ? ` · ${latencyMs} ms for the source list` : ''}
          </p>
        )}
        {error && <p role="alert" className="mt-3 text-sm text-mx-danger">{error}</p>}

      <div className="research-layout">
        <div className="research-source-list">
          <div className="research-section-title"><div><span>01 / INTEGRATIONS</span><h2>Source directory</h2></div><Database size={18} /></div>
          {loading && sources.length === 0 && <div className="wx-skeleton" style={{ height: 180 }} />}
          {!loading && sources.length === 0 && <p className="workspace-list-empty">{error ? 'Source information is unavailable right now.' : 'No integrations were returned.'}</p>}
          {grouped.map(({ group, rows }) => (
            <section key={group} className="research-group">
              <h2>{group}</h2>
              {rows.map((source) => {
                const view = describeSource(source, probed);
                return (
                  <button
                    key={source.source_id}
                    type="button"
                    className={`research-row${selectedId === source.source_id ? ' is-selected' : ''}`}
                    aria-pressed={selectedId === source.source_id}
                    onClick={() => setSelectedId(source.source_id)}
                  >
                    <div>
                      <p className="text-sm text-mx-text">{source.service_name}</p>
                      <p className="text-[11px] text-mx-muted">{source.provider}</p>
                    </div>
                    <span className={`status-pill is-${view.tone}`}>
                      {TONE_ICON[view.tone]}
                      {view.label}
                    </span>
                  </button>
                );
              })}
            </section>
          ))}

          <section className="research-external space-y-3 mt-6">
            <div className="research-section-title"><div><span>02 / REFERENCE LIBRARY</span><h2>External research</h2></div><ArrowUpRight size={18} /></div>
            {!loading && Object.keys(links).length === 0 && <p className="workspace-list-empty">{error ? 'Research links are unavailable right now.' : 'No external research links are available.'}</p>}
            {Object.entries(links).map(([key, item]) => (
              <a
                key={key}
                href={item.url}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-2 p-4 rounded-lg border border-mx-border hover:bg-mx-panel text-sm"
              >
                <ExternalLink className="w-4 h-4" />
                <span>{key}</span>
                <span className="status-pill is-link ml-auto">Link only</span>
              </a>
            ))}
          </section>
        </div>

        <aside className="research-detail" aria-live="polite">
          <span className="workspace-guidance-kicker">SOURCE DETAILS</span>
          {!selected && <p className="text-sm text-mx-muted">Select a source to read its role, auth requirement, and last result.</p>}
          {selected && selectedView && (
            <>
              <p className="text-[11px] uppercase tracking-widest text-mx-muted">{selected.provider}</p>
              <h2>{selected.service_name}</h2>
              <span className={`status-pill is-${selectedView.tone}`}>
                {TONE_ICON[selectedView.tone]}
                {selectedView.label}
              </span>
              <dl>
                <div>
                  <dt>What it does</dt>
                  <dd>{selected.dataset_id || selected.service_name} · {selected.integration_status}</dd>
                </div>
                <div>
                  <dt>Authentication</dt>
                  <dd>{selected.authentication_required ? 'Required' : 'Not required'}</dd>
                </div>
                <div>
                  <dt>Last result</dt>
                  <dd>
                    {probed
                      ? selected.last_error || (selected.availability_status === 'OK' ? 'Probe succeeded' : selectedView.label)
                      : 'Not checked yet'}
                  </dd>
                </div>
                <div>
                  <dt>Last checked</dt>
                  <dd>{probed && checkedAt ? new Date(checkedAt).toLocaleString() : 'Not checked yet'}</dd>
                </div>
                {selected.documentation_url && (
                  <div>
                    <dt>Docs</dt>
                    <dd>
                      <a href={selected.documentation_url} target="_blank" rel="noreferrer">
                        {selected.documentation_url}
                      </a>
                    </dd>
                  </div>
                )}
              </dl>
            </>
          )}
        </aside>
      </div>
    </div>
  );
};
