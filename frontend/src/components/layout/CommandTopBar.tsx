import React, { useEffect, useState } from 'react';
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom';
import { Compass, Play, Activity } from 'lucide-react';
import { MarineXApi } from '../../services/api';
import { crumbForPath } from '../../config/shellNav';
import { PIPELINE_EVENT } from '../../config/theme';
import { ThemeToggle } from './ThemeToggle';
import { useMarinexStore } from '../../store/useMarinexStore';

export const CommandTopBar: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const setPipelineNotice = useMarinexStore((s) => s.setPipelineNotice);
  const [apiConnected, setApiConnected] = useState<boolean | null>(null);
  const [utcTime, setUtcTime] = useState('');
  const [running, setRunning] = useState(false);
  const [pipelineError, setPipelineError] = useState<string | null>(null);
  const [pipelineLog, setPipelineLog] = useState<string | null>(null);
  const crumbs = crumbForPath(location.pathname);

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
    setPipelineError(null);
    setPipelineLog('Demonstration pipeline running. Stage progress is reported when the backend returns.');
    setPipelineNotice('Demonstration pipeline running.');
    try {
      await MarineXApi.runDemoPipeline();
      setPipelineLog('Demonstration pipeline finished. Opening investigations.');
      setPipelineNotice('Demonstration pipeline finished.');
      navigate('/investigations');
      window.setTimeout(() => setPipelineLog(null), 6000);
    } catch {
      setPipelineError('Demo pipeline failed. Check the backend and try again.');
      setPipelineLog(null);
      setPipelineNotice(null);
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    const onRun = () => {
      if (!running) void runPipeline();
    };
    window.addEventListener(PIPELINE_EVENT, onRun);
    return () => window.removeEventListener(PIPELINE_EVENT, onRun);
  });

  const dotClass =
    apiConnected === true
      ? 'bg-mx-success'
      : apiConnected === false
        ? 'bg-mx-danger'
        : 'bg-mx-muted';

  return (
    <>
      <header className="workspace-topbar h-16 shrink-0 z-20 flex items-center px-4 sm:px-6 gap-4">
        <NavLink to="/app" className="flex items-center gap-2 sm:gap-3 min-w-0">
          <div className="w-8 h-8 rounded-full bg-mx-selected border border-mx-border flex items-center justify-center text-mx-text">
            <Compass className="w-4 h-4" />
          </div>
          <div className="hidden sm:block">
            <span className="font-heading font-semibold text-sm text-mx-text">MARINeX</span>
            <span className="hidden lg:block text-[9px] font-mono text-mx-muted uppercase tracking-widest">
              Maritime Intelligence
            </span>
          </div>
          <span className="sr-only sm:hidden">MARINeX Maritime Intelligence</span>
        </NavLink>

        <nav className="workspace-crumbs hidden md:flex" aria-label="Breadcrumb">
          <Link to="/app">{crumbs.parent}</Link>
          <span>/</span>
          <strong>{crumbs.current}</strong>
        </nav>

        <div className="flex items-center gap-3 ml-auto">
          <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-md border border-mx-border bg-mx-surface text-[11px] font-mono text-mx-muted">
            <span className={`w-1.5 h-1.5 rounded-full ${dotClass}`} />
            <Activity className="w-3 h-3" />
            <span>{apiConnected ? 'API connected' : apiConnected === false ? 'API offline' : 'Checking…'}</span>
            <span>·</span>
            <span>{utcTime}</span>
          </div>
          {pipelineError && <span role="alert" className="text-xs text-mx-danger max-w-48">{pipelineError}</span>}
          <ThemeToggle compact />
          <button type="button" onClick={() => void runPipeline()} disabled={running} title="Run the demonstration pipeline" className="mx-btn-primary h-9 whitespace-nowrap">
            <Play className="w-3 h-3 fill-current" />
            {running ? 'Running demo…' : 'Run pipeline'}
          </button>
          <NavLink to="/settings" className="text-xs text-mx-muted hover:text-mx-sand">
            Settings
          </NavLink>
        </div>
      </header>
      {(running || pipelineLog) && (
        <div className={`pipeline-strip${running ? '' : ' is-done'}`} role="status">
          <strong>{running ? 'Pipeline' : 'Pipeline finished'}</strong>
          <span>{pipelineLog}</span>
        </div>
      )}
    </>
  );
};
