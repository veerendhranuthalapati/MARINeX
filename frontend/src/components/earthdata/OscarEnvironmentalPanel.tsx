import React, { useState } from 'react';
import { MarineXApi } from '../../services/api';

export const OscarEnvironmentalPanel: React.FC<{ lat?: number; lon?: number }> = ({ lat = 19.25, lon = 71.3 }) => {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await MarineXApi.fetchOscarPoint({
        latitude: lat,
        longitude: lon,
        timestamp: new Date().toISOString(),
      });
      setData(res);
    } catch (e: any) {
      setData(null);
      setError(e?.response?.data?.detail || 'OSCAR unavailable — enable NASA_OSCAR_ENABLED and Earthdata credentials.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <OscarPanelBody data={data} error={error} loading={loading} onLoad={load} lat={lat} lon={lon} />
  );
};

function OscarPanelBody({
  data,
  error,
  loading,
  onLoad,
  lat,
  lon,
}: {
  data: any;
  error: string | null;
  loading: boolean;
  onLoad: () => void;
  lat: number;
  lon: number;
}) {
  return (
    <div className="mx-panel p-4 space-y-3">
      <p className="text-xs font-mono uppercase tracking-wider text-mx-muted">Environmental data (NASA OSCAR)</p>
      <p className="text-xs text-mx-secondary">
        PO.DAAC OSCAR L4 NRT (0.25°). Wind forcing shown separately from drift baseline; currents from OSCAR only.
      </p>
      <button type="button" className="mx-btn-ghost" onClick={() => void onLoad()} disabled={loading}>
        {loading ? 'Loading…' : `Sample currents @ ${lat.toFixed(2)}°, ${lon.toFixed(2)}°`}
      </button>
      {error && <p className="text-xs text-mx-danger font-mono">{error}</p>}
      {data && (
        <dl className="text-xs font-mono space-y-1">
          <div className="flex justify-between">
            <dt className="text-mx-muted">u</dt>
            <dd>{data.u_component_mps} m/s</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-mx-muted">v</dt>
            <dd>{data.v_component_mps} m/s</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-mx-muted">Resolution</dt>
            <dd>0.25° (daily mean)</dd>
          </div>
          <p className="text-[10px] text-mx-muted pt-1">DOI 10.5067/OSCAR-25N20</p>
        </dl>
      )}
    </div>
  );
}
