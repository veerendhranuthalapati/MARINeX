import React, { useState } from 'react';
import { useLocation } from 'react-router-dom';
import { RouteTransition } from '../components/layout/RouteTransition';
import { CommandSidebar } from '../components/layout/CommandSidebar';
import { CommandTopBar } from '../components/layout/CommandTopBar';
import { PageHero } from '../components/layout/PageHero';
import { EvidenceDrawer } from '../components/investigation/EvidenceDrawer';
import { useMarinexStore } from '../store/useMarinexStore';
import '../styles/workspace-visual.css';

export const AppLayout: React.FC<{ embedded?: boolean }> = ({ embedded = false }) => {
  const { pipelineNotice } = useMarinexStore();
  const location = useLocation();
  const [mobileNav, setMobileNav] = useState(false);
  const mapHeavy = /\/(detection|satellite-discovery|intelligence\/drift|intelligence\/ais)/.test(location.pathname);
  const overview = location.pathname === '/app';
  const mapWorkbench = location.pathname === '/satellite-discovery' || location.pathname === '/intelligence/drift';
  return (
    <div className={`marinex-workspace ${embedded ? 'is-embedded h-full min-h-full' : 'h-screen'}${mapHeavy ? ' is-map-heavy' : ''}${overview ? ' is-overview' : ''}${mapWorkbench ? ' is-map-workbench' : ''} w-full flex bg-mx-bg text-mx-text overflow-hidden`}>
      {!embedded && (
      <div className={`${mobileNav ? 'fixed inset-0 z-40 flex' : 'hidden'} lg:flex`}>
        <div
          className="lg:hidden absolute inset-0 bg-black/50"
          onClick={() => setMobileNav(false)}
          aria-hidden
        />
        <CommandSidebar onNavigate={() => setMobileNav(false)} />
      </div>
      )}

      <div className="flex-1 flex flex-col min-w-0">
        <CommandTopBar />
        {pipelineNotice && (
          <div className="px-4 py-2 text-[11px] font-mono border-b border-mx-border bg-mx-panel text-mx-accent">
            {pipelineNotice}
          </div>
        )}
        <main className="workspace-scroll flex-1 overflow-auto w-full">
          <div className="workspace-frame">
            {embedded && !mapWorkbench && <PageHero pathname={location.pathname} />}
            <RouteTransition />
          </div>
        </main>
      </div>

      <EvidenceDrawer />

      {!embedded && (
      <button
        type="button"
        className="lg:hidden fixed bottom-4 left-4 z-30 px-3 py-2 rounded-lg bg-mx-selected text-mx-text border border-mx-border text-[10px] font-mono uppercase"
        onClick={() => setMobileNav(true)}
      >
        Menu
      </button>
      )}
    </div>
  );
};
