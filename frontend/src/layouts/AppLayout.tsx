import React, { useState } from 'react';
import { RouteTransition } from '../components/layout/RouteTransition';
import { CommandSidebar } from '../components/layout/CommandSidebar';
import { CommandTopBar } from '../components/layout/CommandTopBar';
import { EvidenceDrawer } from '../components/investigation/EvidenceDrawer';
import { useMarinexStore } from '../store/useMarinexStore';

export const AppLayout: React.FC = () => {
  const { pipelineNotice } = useMarinexStore();
  const [mobileNav, setMobileNav] = useState(false);
  return (
    <div className="h-screen w-full flex bg-mx-bg text-mx-text overflow-hidden">
      <div className={`${mobileNav ? 'fixed inset-0 z-40 flex' : 'hidden'} lg:flex`}>
        <div
          className="lg:hidden absolute inset-0 bg-black/50"
          onClick={() => setMobileNav(false)}
          aria-hidden
        />
        <CommandSidebar />
      </div>

      <div className="flex-1 flex flex-col min-w-0">
        <CommandTopBar />
        {pipelineNotice && (
          <div className="px-4 py-2 text-[11px] font-mono border-b border-mx-border bg-mx-panel text-mx-accent">
            {pipelineNotice}
          </div>
        )}
        <main className="flex-1 overflow-auto p-5 lg:p-7 max-w-[1680px] w-full mx-auto">
          <RouteTransition />
        </main>
      </div>

      <EvidenceDrawer />

      <button
        type="button"
        className="lg:hidden fixed bottom-4 left-4 z-30 px-3 py-2 rounded-lg bg-mx-primary text-white text-[10px] font-mono uppercase"
        onClick={() => setMobileNav(true)}
      >
        Menu
      </button>
    </div>
  );
};
