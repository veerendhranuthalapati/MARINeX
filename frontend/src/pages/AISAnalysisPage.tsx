import React, { useMemo, useState, useEffect, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import { MarineXApi } from '../services/api';
import { Vessel, AISPoint } from '../types';
import { Search, Ship, ArrowUpRight } from 'lucide-react';
import { Link } from 'react-router-dom';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip as RechartsTooltip,
  CartesianGrid,
} from 'recharts';
import '../styles/workspace-pages.css';

const CHART = {
  grid: 'var(--chart-grid)',
  axis: 'var(--chart-axis)',
  tick: { fill: 'var(--chart-axis)', fontSize: 11 },
  line: 'var(--info)',
};

function sogOf(pt: AISPoint): number | null {
  const value = pt.speed_over_ground_knots ?? pt.speed;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function cogOf(pt: AISPoint): number | null {
  const value = pt.course_over_ground_deg ?? pt.course;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export const AISAnalysisPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const [vessels, setVessels] = useState<Vessel[]>([]);
  const [selectedVessel, setSelectedVessel] = useState<Vessel | null>(null);
  const [trajectory, setTrajectory] = useState<AISPoint[]>([]);
  const [loadingTracks, setLoadingTracks] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [loadingVessels, setLoadingVessels] = useState(true);
  const [vesselError, setVesselError] = useState<string | null>(null);
  const [trackError, setTrackError] = useState<string | null>(null);
  const trackRequest = useRef(0);

  useEffect(() => {
    loadVessels();
  }, []);

  const loadVessels = async () => {
    setLoadingVessels(true);
    setVesselError(null);
    try {
      const data = await MarineXApi.getVessels();
      setVessels(data);

      const queryMmsi = searchParams.get('mmsi');
      if (queryMmsi) {
        const found = data.find((v) => v.mmsi === Number(queryMmsi));
        if (found) selectVessel(found);
      } else if (data.length > 0) {
        selectVessel(data[0]);
      }
    } catch (err) {
      console.error('Failed to load vessels:', err);
      setVesselError('Vessels could not be loaded. Check the connection and try again.');
    } finally {
      setLoadingVessels(false);
    }
  };

  const selectVessel = async (vessel: Vessel) => {
    const requestId = ++trackRequest.current;
    setSelectedVessel(vessel);
    setTrajectory([]);
    setTrackError(null);
    setLoadingTracks(true);
    try {
      const pts = await MarineXApi.getVesselTrajectory(vessel.id);
      pts.sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime());
      if (trackRequest.current === requestId) setTrajectory(pts);
    } catch (err) {
      console.error('Failed to load trajectory for MMSI:', vessel.mmsi);
      if (trackRequest.current === requestId) setTrackError('The track could not be loaded for this vessel.');
    } finally {
      if (trackRequest.current === requestId) setLoadingTracks(false);
    }
  };

  const chartData = trajectory.map((pt) => ({
    time: new Date(pt.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    sog: sogOf(pt),
  }));

  const stats = useMemo(() => {
    const speeds = trajectory.map(sogOf).filter((v): v is number => v !== null);
    if (speeds.length === 0) {
      return { min: '—', max: '—', mean: '—' };
    }
    const min = Math.min(...speeds);
    const max = Math.max(...speeds);
    const mean = speeds.reduce((sum, n) => sum + n, 0) / speeds.length;
    return {
      min: `${min.toFixed(1)} kts`,
      max: `${max.toFixed(1)} kts`,
      mean: `${mean.toFixed(1)} kts`,
    };
  }, [trajectory]);

  const filteredVessels = vessels.filter(
    (v) =>
      v.vessel_name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      v.mmsi.toString().includes(searchQuery)
  );

  const logRows = [...trajectory].reverse();

  return (
    <div className="wx-page">
      <header className="wx-hero">
        <div>
          <p className="wx-kicker">Intelligence</p>
          <h1>AIS tracks</h1>
          <p className="wx-lead">Inspect vessel tracks, speed-over-ground, and course from stored AIS positions.</p>
        </div>
      </header>

      <div className="wx-ais">
        <aside className="wx-ais-list">
          <div className="workspace-list-heading"><span>VESSEL DIRECTORY</span><strong>{loadingVessels ? 'Loading…' : `${filteredVessels.length} shown`}</strong></div>
          <label className="wx-ais-search">
            <Search size={16} />
            <input
              type="text"
              aria-label="Search vessels"
              placeholder="Search vessel name, MMSI..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </label>
          <div className="wx-log">
            {vesselError && <div role="alert" className="workspace-list-empty">{vesselError}<br /><button className="workspace-text-action" type="button" onClick={() => void loadVessels()}>Try again ↗</button></div>}
            {!loadingVessels && !vesselError && filteredVessels.length === 0 && <p className="workspace-list-empty">{vessels.length ? 'No vessels match this search.' : 'No vessels are available yet.'}</p>}
            {filteredVessels.map((v) => {
              const isSelected = selectedVessel?.id === v.id;
              return (
                <button
                  key={v.id}
                  type="button"
                  onClick={() => selectVessel(v)}
                  className={`wx-vessel${isSelected ? ' is-active' : ''}`}
                >
                  <span>
                    <strong>{v.vessel_name}</strong>
                    <span>MMSI {v.mmsi} · {v.flag}</span>
                  </span>
                  <span className="wx-pill">{v.vessel_type}</span>
                </button>
              );
            })}
          </div>
        </aside>

        <section className="wx-ais-main">
          {selectedVessel ? (
            <>
              <div className="wx-ais-head">
                <div>
                  <h2>{selectedVessel.vessel_name}</h2>
                  <p className="wx-ais-meta">
                    MMSI {selectedVessel.mmsi}
                    {' · '}
                    IMO {selectedVessel.imo ?? 'N/A'}
                    {' · '}
                    {selectedVessel.vessel_type}
                    {' · '}
                    {selectedVessel.flag}
                    {selectedVessel.length_m ? ` · ${selectedVessel.length_m} m` : ''}
                  </p>
                </div>
              </div>
              <div className="wx-ais-stats">
                <div>
                  <span>Recorded pings</span>
                  <strong>{loadingTracks ? '…' : trajectory.length}</strong>
                </div>
                <div>
                  <span>Min SOG</span>
                  <strong>{loadingTracks ? '…' : stats.min}</strong>
                </div>
                <div>
                  <span>Mean SOG</span>
                  <strong>{loadingTracks ? '…' : stats.mean}</strong>
                </div>
                <div>
                  <span>Max SOG</span>
                  <strong>{loadingTracks ? '…' : stats.max}</strong>
                </div>
              </div>
              {trackError && <div role="alert" className="workspace-inline-alert">{trackError} <button type="button" className="workspace-text-action" onClick={() => void selectVessel(selectedVessel)}>Try again ↗</button></div>}
              {!loadingTracks && !trackError && trajectory.length === 0 && <p className="workspace-list-empty">No positions are available for this vessel.</p>}
              <div className="wx-chart">
                <h3>Speed over ground</h3>
                <div style={{ height: 240 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
                      <XAxis dataKey="time" stroke={CHART.axis} tick={CHART.tick} />
                      <YAxis stroke={CHART.axis} tick={CHART.tick} domain={['auto', 'auto']} unit=" kts" />
                      <RechartsTooltip />
                      <Line type="monotone" dataKey="sog" stroke={CHART.line} strokeWidth={2} dot={false} name="Speed (kts)" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div className="wx-log-head">
                <span>Waypoint log</span>
                <span>Latest first</span>
              </div>
              <div className="wx-log">
                <table>
                  <thead>
                    <tr>
                      <th>Timestamp (UTC)</th>
                      <th>Coordinates</th>
                      <th>Speed (SOG)</th>
                      <th>Course (COG)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {logRows.map((pt, idx) => (
                      <tr key={idx}>
                        <td>{new Date(pt.timestamp).toUTCString().slice(5, 22)}</td>
                        <td>
                          {pt.latitude.toFixed(4)}°, {pt.longitude.toFixed(4)}°
                        </td>
                        <td>{sogOf(pt) ?? '—'}{sogOf(pt) !== null ? ' kts' : ''}</td>
                        <td>{cogOf(pt) ?? '—'}{cogOf(pt) !== null ? '°' : ''}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="workspace-guidance workspace-guidance-inset"><div className="workspace-guidance-icon"><Ship size={22} /></div><div><span className="workspace-guidance-kicker">TRACK EXPLORER</span><h2>{loadingVessels ? 'Loading vessel directory…' : 'Follow the movement.'}</h2><p>Select a vessel to inspect its recorded positions, speed and course. AIS tracks provide context for analysis; they do not establish responsibility.</p><div className="workspace-guidance-links"><Link to="/intelligence/attribution">Explore attribution <ArrowUpRight size={14} /></Link></div></div></div>
          )}
        </section>
      </div>
    </div>
  );
};
