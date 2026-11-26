import React, { useCallback, useMemo, useState } from 'react';
import { ExternalLink, Search, Download, MapPin } from 'lucide-react';
import { MarineXApi } from '../services/api';
import { MapLibreMap } from '../components/map/MapLibreMap';
import type { OilSlick } from '../types';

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

  const slickFootprints: OilSlick[] = useMemo(() => {
    return results
      .filter((g) => g.footprint_geojson && g.granule_name)
      .slice(0, 12)
      .map((g, i) => ({
        id: `asf_${i}`,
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
    setLoading(true);
    setError(null);
    try {
      const data = await MarineXApi.asfSearch({ west, south, east, north, start, end });
      setResults(data.results || []);
      const vtx = await MarineXApi.asfVertexUrl({ west, south, east, north, start, end });
      setVertexUrl(vtx.url);
    } catch (e: any) {
      setError(e?.response?.data?.detail || e.message || 'ASF search failed');
      setResults([]);
    } finally {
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

  return (
    <div className="space-y-8 max-w-6xl">
      <header className="space-y-2">
        <p className="text-[11px] font-mono uppercase tracking-widest text-mx-muted">Satellite data discovery</p>
        <h1 className="text-2xl font-heading font-semibold text-mx-text">ASF Sentinel-1 catalogue</h1>
        <p className="text-sm text-mx-secondary max-w-2xl">
          Programmatic search via asf_search. Vertex remains the authoritative external UI. Downloads require server-side
          Earthdata credentials.
        </p>
      </header>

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

      {error && <p className="text-sm text-mx-danger font-mono">{error}</p>}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-lg border border-mx-border overflow-hidden min-h-[320px]">
          <MapLibreMap slicks={slickFootprints} center={[(west + east) / 2, (south + north) / 2]} zoom={7.5} height="360px" />
        </div>
        <ResultsList results={results} selected={selected} onSelect={setSelected} onDownload={queueDownload} />
      </div>
    </div>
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
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
          {num('West °', props.west, props.setWest)}
          {num('South °', props.south, props.setSouth)}
          {num('East °', props.east, props.setEast)}
          {num('North °', props.north, props.setNorth)}
          <label className="text-xs text-mx-muted block">
            Start
            <input type="date" className="mx-input mt-1" value={props.start} onChange={(e) => props.setStart(e.target.value)} />
          </label>
          <label className="text-xs text-mx-muted block">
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
    <div className="mx-card space-y-4">
      {header}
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
}: {
  results: Granule[];
  selected: Granule | null;
  onSelect: (g: Granule) => void;
  onDownload: (g: Granule) => void;
}) {
  return (
    <div className="mx-card space-y-3 max-h-[420px] overflow-y-auto">
      <p className="text-sm font-medium text-mx-text">Results ({results.length})</p>
      {!results.length && <p className="text-xs text-mx-muted">Run a search to list acquisitions.</p>}
      {results.map((g) => (
        <button
          key={g.granule_name}
          type="button"
          onClick={() => onSelect(g)}
          className={`w-full text-left p-3 rounded-md border text-xs ${
            selected?.granule_name === g.granule_name ? 'border-mx-primary bg-mx-selected' : 'border-mx-border'
          }`}
        >
          <p className="font-mono text-mx-text truncate">{g.granule_name}</p>
          <p className="text-mx-muted mt-1">
            {g.start_time} · {g.processing_level} · {g.beam_mode}
          </p>
          <span
            role="button"
            tabIndex={0}
            className="inline-flex items-center gap-1 mt-2 text-mx-primary"
            onClick={(e) => {
              e.stopPropagation();
              void onDownload(g);
            }}
            onKeyDown={() => {}}
          >
            <Download className="w-3 h-3" /> Queue download
          </span>
        </button>
      ))}
    </div>
  );
}
