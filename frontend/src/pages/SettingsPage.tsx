import React, { useState, useEffect } from 'react';
import { MarineXApi } from '../services/api';
import { Badge } from '../components/common/Badge';
import { ThemeToggle } from '../components/layout/ThemeToggle';
import {
  Settings,
  Sliders,
  Database,
  Cpu,
  Save,
  RotateCcw,
  CheckCircle2,
  Server,
  Terminal,
} from 'lucide-react';

export const SettingsPage: React.FC = () => {
  // Attribution engine weights
  const [wProx, setWProx] = useState<number>(0.35);
  const [wTemp, setWTemp] = useState<number>(0.25);
  const [wTraj, setWTraj] = useState<number>(0.25);
  const [wBehav, setWBehav] = useState<number>(0.15);

  // Hindcast physics
  const [windFactor, setWindFactor] = useState<number>(3.0);
  const [currentFactor, setCurrentFactor] = useState<number>(100.0);

  // Backend diagnostics
  const [backendHealth, setBackendHealth] = useState<any>(null);
  const [savedSuccess, setSavedSuccess] = useState(false);

  useEffect(() => {
    MarineXApi.checkHealth()
      .then(setBackendHealth)
      .catch(() => setBackendHealth({ status: 'offline' }));
  }, []);

  const handleSave = () => {
    setSavedSuccess(true);
    setTimeout(() => setSavedSuccess(false), 3000);
  };

  const handleReset = () => {
    setWProx(0.35);
    setWTemp(0.25);
    setWTraj(0.25);
    setWBehav(0.15);
    setWindFactor(3.0);
    setCurrentFactor(100.0);
  };

  const totalWeight = Math.round((wProx + wTemp + wTraj + wBehav) * 100);

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      {/* Header */}
      <div>
        <h1 className="text-xl font-extrabold text-mx-text tracking-tight flex items-center gap-2">
          <Settings className="w-6 h-6 token-info" />
          MARINeX Platform & Algorithmic Parameters
        </h1>
        <p className="text-xs text-mx-secondary mt-1">
          Preview attribution and drift parameters and check platform infrastructure health. Changes here are local previews and are not sent to the backend.
        </p>
      </div>

      {savedSuccess && (
        <div className="p-3 rounded-xl token-ok-banner text-xs flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 token-ok" />
          <span>Preview updated in this browser. These values have not been applied to the backend.</span>
        </div>
      )}

      <div className="bg-mx-surface border border-mx-border rounded-xl p-5 shadow-sm space-y-3">
        <h2 className="text-xs font-bold uppercase tracking-wider text-mx-text">Theme</h2>
        <p className="text-xs text-mx-secondary">Ocean (dark) is the default workspace theme. Light keeps the previous look.</p>
        <ThemeToggle />
      </div>

      {/* Attribution Weights Card */}
      <div className="bg-mx-surface border border-mx-border rounded-xl p-5 shadow-sm space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-bold uppercase tracking-wider text-mx-text flex items-center gap-2">
            <Sliders className="w-4 h-4 token-info" />
            Vessel Attribution Multi-Factor Scoring Weights
          </h2>
          <span
            className={`text-xs font-mono font-bold ${
              totalWeight === 100 ? 'token-ok' : 'token-warn'
            }`}
          >
            Total: {totalWeight}%
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="space-y-1.5 p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <div className="flex justify-between text-xs">
              <span className="text-mx-secondary">Spatial Proximity (W_prox)</span>
              <span className="font-mono token-info font-bold">{Math.round(wProx * 100)}%</span>
            </div>
            <input
              type="range"
              aria-label="Spatial Proximity (W_prox)"
              min="0.10"
              max="0.60"
              step="0.05"
              value={wProx}
              onChange={(e) => setWProx(parseFloat(e.target.value))}
              className="w-full accent-[var(--focus)] cursor-pointer"
            />
            <span className="text-[10px] text-mx-muted block">Distance to estimated spill origin</span>
          </div>

          <div className="space-y-1.5 p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <div className="flex justify-between text-xs">
              <span className="text-mx-secondary">Temporal Synchronization (W_temp)</span>
              <span className="font-mono token-warn font-bold">{Math.round(wTemp * 100)}%</span>
            </div>
            <input
              type="range"
              aria-label="Temporal Synchronization (W_temp)"
              min="0.10"
              max="0.50"
              step="0.05"
              value={wTemp}
              onChange={(e) => setWTemp(parseFloat(e.target.value))}
              className="w-full accent-[var(--focus)] cursor-pointer"
            />
            <span className="text-[10px] text-mx-muted block">Timestamp alignment with release time</span>
          </div>

          <div className="space-y-1.5 p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <div className="flex justify-between text-xs">
              <span className="text-mx-secondary">Trajectory Intersection (W_traj)</span>
              <span className="font-mono token-info font-bold">{Math.round(wTraj * 100)}%</span>
            </div>
            <input
              type="range"
              aria-label="Trajectory Intersection (W_traj)"
              min="0.10"
              max="0.50"
              step="0.05"
              value={wTraj}
              onChange={(e) => setWTraj(parseFloat(e.target.value))}
              className="w-full accent-[var(--focus)] cursor-pointer"
            />
            <span className="text-[10px] text-mx-muted block">Course segment path cutting origin polygon</span>
          </div>

          <div className="space-y-1.5 p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <div className="flex justify-between text-xs">
              <span className="text-mx-secondary">Behavioral Anomaly (W_behav)</span>
              <span className="font-mono token-ok font-bold">{Math.round(wBehav * 100)}%</span>
            </div>
            <input
              type="range"
              aria-label="Behavioral Anomaly (W_behav)"
              min="0.05"
              max="0.40"
              step="0.05"
              value={wBehav}
              onChange={(e) => setWBehav(parseFloat(e.target.value))}
              className="w-full accent-[var(--focus)] cursor-pointer"
            />
            <span className="text-[10px] text-mx-muted block">Speed drop or irregular maneuvers</span>
          </div>
        </div>
      </div>

      {/* Backend Health Diagnostics */}
      <div className="bg-mx-surface border border-mx-border rounded-xl p-5 shadow-sm space-y-4">
        <h2 className="text-xs font-bold uppercase tracking-wider text-mx-text flex items-center gap-2">
          <Server className="w-4 h-4 token-info" />
          Backend Service Architecture & Connectivity
        </h2>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs font-mono">
          <div className="p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <span className="text-mx-muted text-[10px] uppercase block">FastAPI Server</span>
            <span className="token-ok font-bold text-sm block mt-1">
              {backendHealth === null ? 'CHECKING…' : backendHealth.status === 'healthy' ? 'HEALTHY' : 'UNREACHABLE'}
            </span>
            <span className="text-mx-muted text-[10px] mt-0.5 block">{backendHealth?.version ? `Version ${backendHealth.version}` : 'Health endpoint'}</span>
          </div>

          <div className="p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <span className="text-mx-muted text-[10px] uppercase block">Database Engine</span>
            <span className="token-info font-bold text-sm block mt-1">
              Not reported
            </span>
            <span className="text-mx-muted text-[10px] mt-0.5 block">Health endpoint does not verify the database</span>
          </div>

          <div className="p-3 rounded-lg bg-mx-bg/60 border border-mx-border">
            <span className="text-mx-muted text-[10px] uppercase block">Spatial Engine</span>
            <span className="token-warn font-bold text-sm block mt-1">
              Not reported
            </span>
            <span className="text-mx-muted text-[10px] mt-0.5 block">Health endpoint does not verify spatial services</span>
          </div>
        </div>
      </div>

      {/* Action Footer */}
      <div className="flex items-center justify-between pt-2">
        <button
          onClick={handleReset}
          className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-mx-bg border border-mx-border hover:bg-mx-elevated text-mx-text text-xs font-semibold"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Reset Defaults</span>
        </button>

        <button
          onClick={handleSave}
          className="mx-btn-primary flex items-center gap-1.5 px-5 py-2 text-xs font-bold"
        >
          <Save className="w-3.5 h-3.5" />
          <span>Preview Values</span>
        </button>
      </div>
    </div>
  );
};
