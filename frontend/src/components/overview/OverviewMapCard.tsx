import React, { Suspense, lazy } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { OilSlick, SatelliteScene } from '../../types';

const MapLibreMap = lazy(() => import('../map/MapLibreMap').then((m) => ({ default: m.MapLibreMap })));

function finitePair(scene: SatelliteScene): [number, number] | null {
  if (scene.metadata_json?.georeferenced === false) return null;
  if (scene.latitude == null || scene.longitude == null) return null;
  const lat = Number(scene.latitude);
  const lon = Number(scene.longitude);
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  if (lat === 0 && lon === 0) return null;
  return [lon, lat];
}

export const OverviewMapCard: React.FC<{
  scenes: SatelliteScene[];
  slicks: OilSlick[];
  loading: boolean;
  scenesAvailable: boolean;
  slicksAvailable: boolean;
  demoSlickIds: Set<string>;
  imageryEnabled: boolean;
  onImageryChange: (enabled: boolean) => void;
}> = ({ scenes, slicks, loading, scenesAvailable, slicksAvailable, demoSlickIds, imageryEnabled, onImageryChange }) => {
  const located = scenes
    .map((scene) => ({ scene, center: finitePair(scene) }))
    .filter((row): row is { scene: SatelliteScene; center: [number, number] } => row.center !== null);
  const locatedIds = new Set(located.map(({ scene }) => scene.id));
  const mappedSlicks = slicks.filter((slick) => locatedIds.has(slick.scene_id) && slick.geometry);
  const demoCount = mappedSlicks.filter((slick) => demoSlickIds.has(slick.id)).length;
  const first = located[0];

  return (
    <section className="overview-map-workspace" aria-label="Maritime map workspace">
      <Suspense fallback={<div className="overview-map-loading">Loading map…</div>}>
        <MapLibreMap key={first ? first.scene.id : 'world'} variant="command" imageryContext imageryEnabled={imageryEnabled} onImageryChange={onImageryChange} showLiveCenter scene={first?.scene} slicks={mappedSlicks}
          center={first?.center ?? [0, 0]} zoom={first ? 7.4 : 1.7} height="100%"
          slickLayerLabel="Stored slick geometries" compactLegend />
      </Suspense>
      <div className="overview-map-caption-card">
        <span className="overview-map-eyebrow">AREA OF INTEREST</span>
        <p>{loading ? 'Loading scene information…' : !scenesAvailable ? 'Scene information is unavailable.' : first ? `${located.length} georeferenced scene${located.length === 1 ? '' : 's'} · ${slicksAvailable ? `${mappedSlicks.length} mapped slick geometr${mappedSlicks.length === 1 ? 'y' : 'ies'}` : 'slick information unavailable'}${demoCount ? ` · ${demoCount} labeled demo` : ''}` : 'World view · no georeferenced scene is stored.'}</p>
        <Link to="/satellite-discovery">Explore satellite scenes <ArrowUpRight size={14} /></Link>
      </div>
    </section>
  );
};
