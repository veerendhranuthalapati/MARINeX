import React, { useCallback, useMemo, useState } from 'react';
import { ExternalLink, Search, Download, MapPin, Satellite, ArrowUpRight } from 'lucide-react';
import { MarineXApi } from '../services/api';
import { MapLibreMap } from '../components/map/MapLibreMap';
import { MapWorkbench } from '../components/map/MapWorkbench';
import type { OilSlick } from '../types';
import './satellite-discovery.css';

type Granule = {
  granule_name?: string;
  platform?: string;
  start_time?: string;
  processing_level?: string;
  beam_mode?: string;
  polarization?: string;
  bytes?: number;
  footprint_geojson?: GeoJSON.Geometry;
};

export const SatelliteDataDiscoveryPage: React.FC = () => {
  const [west, setWest] = useState(71);
  const [south, setSouth] = useState(19);
  const [east, setEast] = useState(72);
  const [north, setNorth] = useState(20);
  const [start, setStart] = useState('2024-01-01');
  const [end, setEnd] = useState('2024-01-14');
  const [results, setResults] = useState<Granule[]>([]);
  const [selected, setSelected] = useState<Granule | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [vertexUrl, setVertexUrl] = useState<string | null>(null);
  const [searched, setSearched] = useState(false);
  const [focus, setFocus] = useState<{ center: [number, number]; zoom: number; revision: number } | null>(null);

  const slickFootprints: OilSlick[] = useMemo(() => {
    return results
      .filter((g) => g.footprint_geojson && g.granule_name)
      .slice(0, 12)
      .map((g) => ({
        id: `asf_${results.indexOf(g)}`,
        scene_id: g.granule_name!,
        geometry: g.footprint_geojson as OilSlick['geometry'],
        area_km2: 0,
        perimeter_km: 0,
        centroid: [],
        confidence: 1,
        detection_method: 'ASF_SEARCH',
        detected_at: g.start_time || new Date().toISOString(),
        length_km: 0,
        width_km: 0,
        orientation_deg: 0,
        compactness: 0,
        attributes: { granule: g.granule_name },
      }));
  }, [results]);

  const runSearch = useCallback(async () => {
    setSearched(true);
    if ([west, east, south, north].every(Number.isFinite) && west >= -180 && east <= 180 && south >= -90 && north <= 90 && west < east && south < north) setFocus((previous) => ({ center: [(west + east) / 2, (south + north) / 2], zoom: 7.5, revision: (previous?.revision ?? 0) + 1 }));
    setLoading(true);
    setError(null);
    setResults([]);
    setSelected(null);
    setVertexUrl(null);
    const vertexRequest = MarineXApi.asfVertexUrl({ west, south, east, north, start, end }).catch(() => null);
    try {
      const data = await MarineXApi.asfSearch({ west, south, east, north, start, end });
      setResults(data.results || []);
    } catch (e: any) {
      const detail = e?.response?.data?.detail;
      if (Array.isArray(detail)) {
        setError(detail.map((item: { msg?: string }) => item.msg || 'Invalid search input').join('; '));
      } else if (e?.response?.status === 500 || !e?.response) {
        const connected = await MarineXApi.checkHealth().then(() => true).catch(() => false);
        setError(connected ? 'The catalogue search failed. Check the backend logs and try again.' : 'MARINeX backend is offline. Start the backend service and try again.');
      } else {
        setError(typeof detail === 'string' ? detail : 'The catalogue search is unavailable. Check the backend connection and ASF service configuration, then try again.');
      }
      setResults([]);
    } finally {
      const vtx = await vertexRequest;
      setVertexUrl(vtx?.url ?? null);
      setLoading(false);
    }
  }, [west, south, east, north, start, end]);

  const queueDownload = async (g: Granule) => {
    if (!g.granule_name) return;
    try {
      await MarineXApi.asfQueueDownload(g.granule_name);
      setSelected(g);
    } catch (e: any) {
      setError(e?.response?.data?.detail || 'Download queue failed');
    }
  };

  const selectResult = (granule: Granule) => {
    setSelected(granule);
    const points: number[][] = [];
    const visit = (value: unknown): void => {
      if (!Array.isArray(value)) return;
      if (value.length >= 2 && typeof value[0] === 'number' && typeof value[1] === 'number') { if (Number.isFinite(value[0]) && Number.isFinite(value[1])) points.push(value); return; }
      value.forEach(visit);
    };
    if (granule.footprint_geojson && 'coordinates' in granule.footprint_geojson) visit(granule.footprint_geojson.coordinates);
    if (points.length) {
      const lons = points.map((p) => p[0]);
      const lats = points.map((p) => p[1]);
      const minLon = Math.min(...lons), maxLon = Math.max(...lons), minLat = Math.min(...lats), maxLat = Math.max(...lats);
      if (maxLon - minLon < 180 && minLon >= -180 && maxLon <= 180 && minLat >= -90 && maxLat <= 90) setFocus((previous) => ({ center: [(minLon + maxLon) / 2, (minLat + maxLat) / 2], zoom: 7.5, revision: (previous?.revision ?? 0) + 1 }));
    }
  };

  return (
    <MapWorkbench title="Satellite search controls" map={<MapLibreMap variant="command" imageryContext showLiveCenter footprintMode slicks={slickFootprints} center={[71.5, 19.5]} zoom={7.5} height="100%" focus={focus}
      selectedSlickId={selected ? `asf_${results.indexOf(selected)}` : null}
      onSelectSlick={(item) => setSelected(results[Number(item.id.replace('asf_', ''))] || null)} />}>
      <header className="workbench-header"><p className="workbench-kicker">OBSERVE / ASF CATALOGUE</p><h1>Find the right scene.</h1><p>Search Sentinel-1 acquisitions and inspect their coverage on the map.</p></header>
      <div className="workbench-body">
      <FilterCard
        west={west}
        south={south}
        east={east}
        north={north}
        setWest={setWest}
        setSouth={setSouth}
        setEast={setEast}
        setNorth={setNorth}
        start={start}
        end={end}
        setStart={setStart}
        setEnd={setEnd}
        onSearch={runSearch}
        loading={loading}
        vertexUrl={vertexUrl}
      />
      <p className="workbench-explainer">{slickFootprints.length} footprints shown on the map (up to 12). Footprints represent catalogue coverage, not oil detections.</p>
      {error && <p role="alert" className="discovery-error">{error}</p>}
        <ResultsList results={results} selected={selected} onSelect={selectResult} onDownload={queueDownload} searched={searched} loading={loading} error={error} />
        <aside className="discovery-detail">
          <span className="discovery-panel-kicker">SCENE DETAILS</span>
          <h2>{selected ? 'Selected acquisition' : 'A closer look'}</h2>
          {selected ? <>
            <p className="discovery-granule">{selected.granule_name || 'Unnamed scene'}</p>
            <dl>{[['Acquired', selected.start_time], ['Platform', selected.platform], ['Processing level', selected.processing_level], ['Beam mode', selected.beam_mode], ['Polarization', selected.polarization]].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value || 'Not available'}</dd></div>)}</dl>
            <button type="button" className="mx-btn-primary" onClick={() => void queueDownload(selected)}><Download size={15} /> Queue download</button>
          </> : <div className="discovery-empty-detail"><div><Satellite size={20} /></div><p>Select an acquisition from the results or map to see its details here.</p></div>}
          <p className="discovery-note">Downloads require server-side Earthdata credentials. ASF Vertex is the authoritative external catalogue.</p>
        </aside>
      </div>
    </MapWorkbench>
  );
};

function FilterCard(props: {
  west: number;
  south: number;
  east: number;
  north: number;
  setWest: (v: number) => void;
  setSouth: (v: number) => void;
  setEast: (v: number) => void;
  setNorth: (v: number) => void;
  start: string;
  end: string;
  setStart: (v: string) => void;
  setEnd: (v: string) => void;
  onSearch: () => void;
  loading: boolean;
  vertexUrl: string | null;
}) {
  const num = (label: string, value: number, onChange: (v: number) => void) => (
    <label className="text-xs text-mx-muted block" key={label}>
      {label}
      <input type="number" step="0.01" className="mx-input mt-1" value={value} onChange={(e) => onChange(parseFloat(e.target.value))} />
    </label>
  );
  return (
    <FilterPanel
      header={
        <div className="flex items-center gap-2">
          <MapPin className="w-4 h-4 text-mx-primary" />
          <span className="text-sm font-medium text-mx-text">Area of interest & filters</span>
        </div>
      }
      body={
        <div className="grid grid-cols-2 gap-3">
          {num('West °', props.west, props.setWest)}
          {num('South °', props.south, props.setSouth)}
          {num('East °', props.east, props.setEast)}
          {num('North °', props.north, props.setNorth)}
          <label className="text-xs text-mx-muted block col-span-2">
            Start
            <input type="date" className="mx-input mt-1" value={props.start} onChange={(e) => props.setStart(e.target.value)} />
          </label>
          <label className="text-xs text-mx-muted block col-span-2">
            End
            <input type="date" className="mx-input mt-1" value={props.end} onChange={(e) => props.setEnd(e.target.value)} />
          </label>
        </div>
      }
      actions={
        <div className="flex flex-wrap gap-2">
          <button type="button" className="mx-btn-primary" onClick={props.onSearch} disabled={props.loading}>
            <Search className="w-3.5 h-3.5" />
            {props.loading ? 'Searching…' : 'Search catalogue'}
          </button>
          {props.vertexUrl && (
            <a href={props.vertexUrl} target="_blank" rel="noreferrer" className="mx-btn-ghost">
              <ExternalLink className="w-3.5 h-3.5" /> Open in ASF Vertex
            </a>
          )}
        </div>
      }
    />
  );
}

function FilterPanel({
  header,
  body,
  actions,
}: {
  header: React.ReactNode;
  body: React.ReactNode;
  actions: React.ReactNode;
}) {
  return (
    <div className="discovery-filters space-y-4">
      <span className="discovery-panel-kicker">01 / DEFINE YOUR SEARCH</span>
      {header}
      <p className="discovery-filter-copy">Set a bounding box and date range to explore available acquisitions.</p>
      {body}
      {actions}
    </div>
  );
}

function ResultsList({
  results,
  selected,
  onSelect,
  onDownload,
  searched,
  loading,
  error,
}: {
  results: Granule[];
  selected: Granule | null;
  onSelect: (g: Granule) => void;
  onDownload: (g: Granule) => void;
  searched: boolean;
  loading: boolean;
  error: string | null;
}) {
  return (
    <section className="discovery-results">
      <div className="discovery-panel-heading"><div><span className="discovery-panel-kicker">02 / EXPLORE ACQUISITIONS</span><h2>Search results</h2></div><span className="discovery-count">{results.length} scenes</span></div>
      <div className="discovery-result-scroll" aria-live="polite">
      {!results.length && <div className="discovery-empty"><Search size={20} /><p>{loading ? 'Searching the catalogue…' : error ? 'Search unavailable. Check the message above and try again.' : searched ? 'No acquisitions found. Try another area or date range.' : 'Your search results will appear here.'}</p></div>}
      {results.map((g, index) => (
        <div
          key={`${g.granule_name || 'scene'}_${index}`}
          className={`discovery-result ${selected === g ? 'is-selected' : ''}`}
        >
          <button type="button" onClick={() => onSelect(g)} aria-pressed={selected === g} className="discovery-result-select"><span><strong>{g.granule_name || 'Unnamed scene'}</strong><small>{[g.start_time, g.processing_level, g.beam_mode].filter(Boolean).join(' · ') || 'Metadata unavailable'}</small></span><ArrowUpRight size={16} /></button>
          <button
            type="button"
            className="discovery-download"
            onClick={() => void onDownload(g)}
          >
            <Download className="w-3 h-3" /> Queue download
          </button>
        </div>
      ))}
      </div>
    </section>
  );
}
