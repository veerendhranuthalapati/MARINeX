import React, { useEffect, useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { Compass, Play, Activity } from 'lucide-react';
import { MarineXApi } from '../../services/api';

export const CommandTopBar: React.FC = () => {
  const navigate = useNavigate();
  const [apiConnected, setApiConnected] = useState<boolean | null>(null);
  const [utcTime, setUtcTime] = useState('');
  const [running, setRunning] = useState(false);

  useEffect(() => {
    const tick = () => setUtcTime(new Date().toUTCString().slice(17, 25) + ' UTC');
    tick();
    const iv = setInterval(tick, 1000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    const check = async () => {
      try {
        await MarineXApi.checkHealth();
        setApiConnected(true);
      } catch {
        setApiConnected(false);
      }
    };
    check();
    const iv = setInterval(check, 20000);
    return () => clearInterval(iv);
  }, []);

  const runPipeline = async () => {
    setRunning(true);
    try {
      await MarineXApi.runDemoPipeline();
      navigate('/investigations');
    } finally {
      setRunning(false);
    }
  };

  const dotClass =
    apiConnected === true
      ? 'bg-mx-success'
      : apiConnected === false
        ? 'bg-mx-danger'
        : 'bg-mx-muted';

  return (
    <header className="h-16 shrink-0 z-20 border-b border-mx-border bg-mx-bg flex items-center px-6 gap-6">
      <NavLink to="/" className="flex items-center gap-3 min-w-[160px]">
        <div className="w-8 h-8 rounded-md bg-mx-primary flex items-center justify-center text-mx-text">
          <Compass className="w-4 h-4" />
        </div>
        <div className="hidden sm:block">
          <span className="font-heading font-semibold text-sm text-mx-text">MARINeX</span>
          <span className="block text-[9px] font-mono text-mx-muted uppercase tracking-widest">
            Maritime Intelligence
          </span>
        </div>
      </NavLink>

      <div className="flex items-center gap-3 ml-auto">
        <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-md border border-mx-border bg-mx-surface text-[11px] font-mono text-mx-muted">
          <span className={`w-1.5 h-1.5 rounded-full ${dotClass}`} />
          <Activity className="w-3 h-3" />
          <span>{apiConnected ? 'API connected' : apiConnected === false ? 'API offline' : 'Checking…'}</span>
          <span>·</span>
          <span>{utcTime}</span>
        </div>
        <button type="button" onClick={runPipeline} disabled={running} className="mx-btn-primary h-9">
          <Play className="w-3 h-3 fill-current" />
          Run pipeline
        </button>
        <NavLink to="/settings" className="text-xs text-mx-muted hover:text-mx-sand">
          Settings
        </NavLink>
      </div>
    </header>
  );
};
