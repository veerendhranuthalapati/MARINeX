import React, { useState, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import { MarineXApi } from '../services/api';
import { Vessel, AISPoint } from '../types';
import { Badge } from '../components/common/Badge';
import {
  Radio,
  Ship,
  Search,
  Activity,
  Compass,
  Clock,
  TrendingDown,
  ChevronRight,
  Anchor,
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip as RechartsTooltip,
  CartesianGrid,
} from 'recharts';
import { PageShell } from '../components/ui/PageShell';
import { MX_CHART } from '../components/ui/rechartsTheme';

export const AISAnalysisPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const [vessels, setVessels] = useState<Vessel[]>([]);
  const [selectedVessel, setSelectedVessel] = useState<Vessel | null>(null);
  const [trajectory, setTrajectory] = useState<AISPoint[]>([]);
  const [loadingTracks, setLoadingTracks] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  useEffect(() => {
    loadVessels();
  }, []);

  const loadVessels = async () => {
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
    }
  };

  const selectVessel = async (vessel: Vessel) => {
    setSelectedVessel(vessel);
    setLoadingTracks(true);
    try {
      const pts = await MarineXApi.getVesselTrajectory(vessel.id);
      // Sort chronologically
      pts.sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime());
      setTrajectory(pts);
    } catch (err) {
      console.error('Failed to load trajectory for MMSI:', vessel.mmsi);
    } finally {
      setLoadingTracks(false);
    }
  };

  const chartData = trajectory.map((pt) => ({
    time: new Date(pt.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    sog: pt.speed_over_ground_knots,
    cog: pt.course_over_ground_deg,
    distance: pt.distance_to_origin_km || 0,
  }));

  const filteredVessels = vessels.filter(
    (v) =>
      v.vessel_name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      v.mmsi.toString().includes(searchQuery)
  );

  return (
    <PageShell
      kicker="Intelligence"
      title="AIS Vessel Telemetry & Kinematics"
      subtitle="Inspect vessel tracks, speed-over-ground anomalies, course changes, and CPA to spill coordinates."
    >
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Vessel List (4 cols) */}
        <div className="lg:col-span-4 space-y-3">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-2.5 text-mx-muted" />
            <input
              type="text"
              placeholder="Search vessel name, MMSI..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="mx-input pl-9"
            />
          </div>

          <div className="space-y-2 max-h-[600px] overflow-y-auto pr-1">
            {filteredVessels.map((v) => {
              const isSelected = selectedVessel?.id === v.id;
              return (
                <div
                  key={v.id}
                  onClick={() => selectVessel(v)}
                  className={`p-3 rounded-xl border transition-all cursor-pointer ${
                    isSelected
                      ? 'bg-mx-activeNav border-mx-borderActive shadow-[0_0_20px_rgba(22,119,255,0.12)]'
                      : 'bg-mx-panel border-mx-border hover:border-mx-borderActive'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <div className="p-2 rounded-lg bg-mx-bg border border-mx-border text-cyan-400">
                        <Ship className="w-4 h-4" />
                      </div>
                      <div>
                        <h4 className="font-bold text-xs text-mx-text">{v.vessel_name}</h4>
                        <div className="text-[10px] text-mx-secondary font-mono">
                          MMSI: {v.mmsi} • Flag: {v.flag}
                        </div>
                      </div>
                    </div>
                    <Badge variant="info" size="sm">
                      {v.vessel_type}
                    </Badge>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Kinematics Charts & Trackpoints (8 cols) */}
        <div className="lg:col-span-8 space-y-4">
          {selectedVessel ? (
            <>
              {/* Vessel Telemetry Header Card */}
              <div className="mx-card flex flex-wrap items-center justify-between gap-4 !p-4">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-extrabold text-mx-text">
                      {selectedVessel.vessel_name}
                    </h2>
                    <Badge variant="primary" size="sm">
                      MMSI: {selectedVessel.mmsi}
                    </Badge>
                    <Badge variant="neutral" size="sm">
                      IMO: {selectedVessel.imo || 'N/A'}
                    </Badge>
                  </div>
                  <div className="flex items-center gap-3 text-xs text-mx-secondary font-mono mt-1">
                    <span>Type: {selectedVessel.vessel_type}</span>
                    <span>•</span>
                    <span>Flag: {selectedVessel.flag}</span>
                    <span>•</span>
                    <span>Length: {selectedVessel.length_m || 240}m</span>
                  </div>
                </div>

                <div className="flex items-center gap-3">
                  <div className="text-right font-mono text-xs">
                    <div className="text-mx-secondary">Recorded Pings</div>
                    <div className="text-mx-text font-bold">{trajectory.length} AIS positions</div>
                  </div>
                </div>
              </div>

              {/* SOG Speed-Over-Ground Chart */}
              <div className="mx-card !p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-mx-text flex items-center gap-2">
                    <Activity className="w-4 h-4 text-cyan-400" />
                    Speed Over Ground (SOG) Kinematics Profile
                  </h3>
                  <span className="text-[10px] font-mono text-mx-muted">Knots vs Time</span>
                </div>

                <div className="h-[260px] w-full min-h-[200px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={MX_CHART.margin}>
                      <CartesianGrid strokeDasharray="3 3" stroke={MX_CHART.gridStroke} />
                      <XAxis dataKey="time" stroke={MX_CHART.axisStroke} tick={MX_CHART.tick} />
                      <YAxis stroke={MX_CHART.axisStroke} tick={MX_CHART.tick} domain={['auto', 'auto']} unit=" kts" />
                      <RechartsTooltip contentStyle={MX_CHART.tooltip.contentStyle} labelStyle={MX_CHART.tooltip.labelStyle} />
                      <Line
                        type="monotone"
                        dataKey="sog"
                        stroke={MX_CHART.line.stroke}
                        strokeWidth={MX_CHART.line.strokeWidth}
                        dot={false}
                        activeDot={{ r: 4, fill: '#35D5F5' }}
                        name="Speed (kts)"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Waypoint Telemetry Log Table */}
              <div className="mx-panel overflow-hidden">
                <div className="px-4 py-2.5 bg-mx-bg/90 text-xs font-bold uppercase tracking-wider text-mx-text font-mono flex items-center justify-between">
                  <span>Chronological Waypoint Log</span>
                  <span className="text-[10px] text-mx-muted font-normal">Latest First</span>
                </div>
                <div className="max-h-48 overflow-y-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-mx-bg/60 text-mx-secondary text-[10px] uppercase border-b border-mx-border">
                      <tr>
                        <th className="p-2.5">Timestamp (UTC)</th>
                        <th className="p-2.5">Coordinates</th>
                        <th className="p-2.5">Speed (SOG)</th>
                        <th className="p-2.5">Course (COG)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-mx-border text-mx-text">
                      {trajectory.map((pt, idx) => (
                        <tr key={idx} className="hover:bg-mx-elevated/40">
                          <td className="p-2.5 text-mx-secondary">
                            {new Date(pt.timestamp).toUTCString().slice(5, 22)}
                          </td>
                          <td className="p-2.5">
                            {pt.latitude.toFixed(4)}°N, {pt.longitude.toFixed(4)}°E
                          </td>
                          <td className="p-2.5 font-bold text-cyan-400">
                            {pt.speed_over_ground_knots} kts
                          </td>
                          <td className="p-2.5 text-mx-text">
                            {pt.course_over_ground_deg}°
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          ) : (
            <div className="mx-card p-8 text-center text-xs text-mx-muted">
              Select a vessel to inspect trajectory kinematics.
            </div>
          )}
        </div>
      </div>
    </PageShell>
  );
};
