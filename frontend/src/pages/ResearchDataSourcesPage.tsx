import React, { useEffect, useState } from 'react';
import { ExternalLink } from 'lucide-react';
import { MarineXApi } from '../services/api';

export const ResearchDataSourcesPage: React.FC = () => {
  const [sources, setSources] = useState<any[]>([]);
  const [links, setLinks] = useState<Record<string, any>>({});
  const [auth, setAuth] = useState<any>(null);

  useEffect(() => {
    void (async () => {
      const [src, lnk, st] = await Promise.all([
        MarineXApi.getEarthdataSources(),
        MarineXApi.getResearchLinks(),
        MarineXApi.getEarthdataAuthStatus(),
      ]);
      setSources(src.sources || []);
      setLinks(lnk);
      setAuth(st);
    })();
  }, []);

  return (
    <div className="space-y-8 max-w-4xl">
      <header>
        <p className="text-[11px] font-mono uppercase tracking-widest text-mx-muted">Research & data sources</p>
        <h1 className="text-2xl font-heading font-semibold text-mx-text">External integrations</h1>
        <p className="text-sm text-mx-secondary mt-1">
          Connectivity health, citations, and external analysis tools. Earthdata auth:{' '}
          <span className="font-mono text-mx-sand">{auth?.auth_configured ? 'configured' : 'not configured'}</span>
        </p>
      </header>

      <div className="space-y-2">
        {sources.map((s) => (
          <div key={s.source_id} className="mx-card flex flex-col sm:flex-row sm:items-center gap-2 justify-between">
            <div>
              <p className="text-sm text-mx-text">{s.service_name}</p>
              <p className="text-[10px] font-mono text-mx-muted">{s.integration_status}</p>
            </div>
            <span className="text-[10px] font-mono text-mx-secondary">{s.availability_status}</span>
          </div>
        ))}
      </div>

      <section className="space-y-3">
        <h2 className="text-sm font-heading text-mx-text">External research</h2>
        {Object.entries(links).map(([key, item]) => (
          <a
            key={key}
            href={item.url}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2 p-4 rounded-lg border border-mx-border hover:bg-mx-panel text-sm"
          >
            <ExternalLink className="w-4 h-4 text-mx-primary" />
            <span>{key}</span>
            <span className="text-xs text-mx-muted ml-auto hidden sm:inline">{item.integration_status}</span>
          </a>
        ))}
      </section>
    </div>
  );
};
