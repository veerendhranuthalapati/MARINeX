import React, { useState, useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, Play } from 'lucide-react';
import { MarineXApi } from '../services/api';
import { OilSlick, DriftSimulation } from '../types';
import { CategoryBadge } from '../components/investigation/CategoryBadge';
import { TimelineScrubber } from '../components/investigation/TimelineScrubber';
import { OscarEnvironmentalPanel } from '../components/earthdata/OscarEnvironmentalPanel';
import { MapLibreMap } from '../components/map/MapLibreMap';
import { MapWorkbench } from '../components/map/MapWorkbench';
import { useMarinexStore } from '../store/useMarinexStore';

export const DriftPage: React.FC = () => {
  const [slicks, setSlicks] = useState<OilSlick[]>([]);
  const [selectedSlickId, setSelectedSlickId] = useState('');
  const [durationHours, setDurationHours] = useState(6.0);
  const [windFactor, setWindFactor] = useState(3.0);
  const [simulating, setSimulating] = useState(false);
  const [simulation, setSimulation] = useState<DriftSimulation | null>(null);
  const [loadingSlicks, setLoadingSlicks] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [simulationError, setSimulationError] = useState<string | null>(null);
  const [focus, setFocus] = useState<{ center: [number, number]; zoom: number; revision: number } | null>(null);
  const simulationRequest = useRef(0);
  const setTimelineHours = useMarinexStore((state) => state.setTimelineHours);

  useEffect(() => { void loadSlicks(); }, []);

  const loadSlicks = async () => {
    try {
      const data = await MarineXApi.getSlicks();
      setSlicks(data);
      if (data.length > 0) {
        setSelectedSlickId(data[0].id);
        const requestId = ++simulationRequest.current;
        const sim = await MarineXApi.runDriftHindcast(data[0].id, 6.0).catch(() => null);
        if (simulationRequest.current === requestId) {
          setSimulation(sim);
          if (!sim) setSimulationError('The initial hindcast could not be loaded. Try running the simulation again.');
        }
      }
    } catch (err) {
      console.error('Failed to load slicks:', err);
      setLoadError('Slicks could not be loaded. Check the connection and try again.');
    } finally { setLoadingSlicks(false); }
  };

  const handleRunSimulation = async () => {
    if (!selectedSlickId) return;
    const requestId = ++simulationRequest.current;
    setSimulating(true); setSimulation(null); setSimulationError(null);
    try {
      const sim = await MarineXApi.runDriftHindcast(selectedSlickId, durationHours, windFactor);
      if (simulationRequest.current === requestId) setSimulation(sim);
    } catch (err) {
      console.error('Drift simulation error:', err);
      if (simulationRequest.current === requestId) setSimulationError('The hindcast could not be completed. Check the selected slick and try again.');
    } finally { if (simulationRequest.current === requestId) setSimulating(false); }
  };

  const selectedSlick = slicks.find((s) => s.id === selectedSlickId);
  useEffect(() => {
    const lon = selectedSlick?.centroid_lon ?? selectedSlick?.centroid?.[0];
    const lat = selectedSlick?.centroid_lat ?? selectedSlick?.centroid?.[1];
    if (typeof lon === 'number' && typeof lat === 'number' && Number.isFinite(lon) && Number.isFinite(lat) && Math.abs(lon) <= 180 && Math.abs(lat) <= 90) {
      setFocus((previous) => ({ center: [lon, lat], zoom: 8, revision: (previous?.revision ?? 0) + 1 }));
    }
  }, [selectedSlickId, selectedSlick]);

  const actualHours = simulation ? Math.abs(Date.parse(simulation.start_time) - Date.parse(simulation.end_time)) / 3600000 : 0;
  const replayHours = Number.isFinite(actualHours) && actualHours > 0 ? actualHours : 0;
  const replayCoordinates = simulation?.trajectory_geometry?.type === 'LineString' ? simulation.trajectory_geometry.coordinates : null;
  const canReplay = simulation?.direction?.toUpperCase() === 'HINDCAST' && replayHours > 0 && Array.isArray(replayCoordinates) && replayCoordinates.length >= 2 && replayCoordinates.every((c: unknown) => Array.isArray(c) && c.length >= 2 && Number.isFinite(c[0]) && Number.isFinite(c[1]));
  useEffect(() => { if (simulation && replayHours > 0) setTimelineHours(replayHours); }, [simulation, replayHours, setTimelineHours]);

  return <MapWorkbench title="Drift analysis controls" map={<MapLibreMap variant="command" imageryContext showLiveCenter driftReplay slick={selectedSlick} drift={simulation} center={[0, 0]} zoom={1.7} height="100%" focus={focus} />}>
    <header className="workbench-header"><p className="workbench-kicker">ANALYSE / DRIFT HINDCAST</p><h1>Lagrangian drift.</h1><p>Explore a simulated backward trajectory. Results depend on environmental inputs and require analyst review.</p><div className="mt-3"><CategoryBadge category="SIMULATED" size="xs" /></div></header>
    <div className="workbench-body">
      {loadError && <div role="alert" className="workspace-inline-alert">{loadError} <button className="workspace-text-action" type="button" onClick={() => { setLoadingSlicks(true); setLoadError(null); void loadSlicks(); }}>Try again ↗</button></div>}
      {simulationError && <p role="alert" className="workspace-inline-alert">{simulationError}</p>}
      {!loadingSlicks && !loadError && !slicks.length && <div className="workbench-card"><h2>Start with a detected slick.</h2><p className="workbench-explainer">A slick is needed to run a hindcast. Simulation results are estimates, not observed trajectories.</p><Link className="workspace-text-action" to="/detection">Open detection <ArrowUpRight size={14} /></Link></div>}
      <section className="workbench-card space-y-4">
        <div><span className="workbench-kicker">01 / CONFIGURATION</span><h2>Simulation parameters</h2></div>
        <label className="workbench-label">Target slick geometry<select value={selectedSlickId} onChange={(e) => { simulationRequest.current += 1; setSelectedSlickId(e.target.value); setSimulation(null); setSimulationError(null); setSimulating(false); }} className="mx-input mt-1">
          {!slicks.length && <option value="">{loadingSlicks ? 'Loading slicks…' : 'No slicks available'}</option>}
          {slicks.map((s) => <option key={s.id} value={s.id}>{s.id.slice(0, 16)}... ({s.area_km2?.toFixed(2)} km²)</option>)}
        </select></label>
        <label className="workbench-label"><span>Lookback horizon <strong>{durationHours.toFixed(1)} hrs</strong></span><input type="range" min="1" max="24" step="1" value={durationHours} onChange={(e) => setDurationHours(parseFloat(e.target.value))} /></label>
        <label className="workbench-label"><span>Wind leeway factor <strong>{windFactor.toFixed(1)}%</strong></span><input type="range" min="1" max="5" step="0.5" value={windFactor} onChange={(e) => setWindFactor(parseFloat(e.target.value))} /><small>Standard empirical leeway: 3.0% to 3.5%</small></label>
        <button type="button" onClick={handleRunSimulation} disabled={simulating || !selectedSlickId} className="mx-btn-primary w-full disabled:opacity-50"><Play size={14} />{simulating ? 'Computing plume…' : 'Simulate hindcast'} <ArrowUpRight size={14} /></button>
      </section>
      <section className="workbench-card"><span className="workbench-kicker">02 / REPLAY</span><h2>Hindcast trajectory</h2>{canReplay ? <><TimelineScrubber maxHours={replayHours} step={Math.min(0.5, replayHours)} /><p className="workbench-explainer mt-3">The moving marker interpolates the simulated mean trajectory; it is not an observed vessel or oil position.</p></> : <p className="workbench-explainer">Run a hindcast with a stored trajectory to explore its timeline.</p>}</section>
      <section className="workbench-card"><span className="workbench-kicker">03 / TELEMETRY</span><h2>Simulation details</h2><dl className="workbench-telemetry"><div><dt>Model engine</dt><dd>{simulation?.model_name || 'Not run'}</dd></div><div><dt>Net drift distance</dt><dd>{simulation?.uncertainty?.total_drift_distance_km ?? '—'} km</dd></div><div><dt>Integration step</dt><dd>{simulation?.parameters?.time_step_seconds != null ? `${simulation.parameters.time_step_seconds}s` : '—'}</dd></div><div><dt>Plume particles</dt><dd>{simulation ? simulation.parameters?.num_particles ?? simulation.particles?.length ?? '—' : '—'}</dd></div></dl></section>
      <OscarEnvironmentalPanel lat={selectedSlick?.centroid_lat ?? 19.25} lon={selectedSlick?.centroid_lon ?? 71.3} />
      <section className="workbench-card"><span className="workbench-kicker">METHOD</span><h2>Lagrangian displacement</h2><p className="workbench-explainer">dx/dt = − [u<sub>current</sub> + α<sub>leeway</sub> · W<sub>wind</sub>]</p><p className="workbench-explainer mt-2">Backward integration traces simulated slick parcels toward candidate origin locations.</p></section>
    </div>
  </MapWorkbench>;
};
