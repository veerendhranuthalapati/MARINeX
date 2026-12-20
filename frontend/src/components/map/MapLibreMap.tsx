import React, { useEffect, useRef, useState } from 'react';
import * as maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { OilSlick, DriftSimulation, AISPoint, VesselCandidate, SatelliteScene } from '../../types';
import { useMarinexStore } from '../../store/useMarinexStore';
import { Layers, Eye, EyeOff, Navigation, Maximize2, RotateCcw } from 'lucide-react';
import { CategoryBadge } from '../ui/CategoryBadge';
import { buildFallbackStyle, getMapRuntimeConfig } from '../../config/mapEnv';

interface MapLibreMapProps {
  scene?: SatelliteScene | null;
  slick?: OilSlick | null;
  slicks?: OilSlick[];
  drift?: DriftSimulation | null;
  aisPoints?: AISPoint[];
  candidates?: VesselCandidate[];
  center?: [number, number]; // [lng, lat]
  zoom?: number;
  height?: string;
  variant?: 'default' | 'command';
  footprintMode?: boolean;
  slickLayerLabel?: string;
  showCoordinates?: boolean;
  compactLegend?: boolean;
  imageryContext?: boolean;
  imageryEnabled?: boolean;
  onImageryChange?: (enabled: boolean) => void;
  focus?: { center: [number, number]; zoom: number; revision: number } | null;
  driftReplay?: boolean;
  showLiveCenter?: boolean;
  selectedSlickId?: string | null;
  onSelectSlick?: (slick: OilSlick) => void;
  onSelectCandidate?: (candidate: VesselCandidate) => void;
}

export const MapLibreMap: React.FC<MapLibreMapProps> = ({
  scene,
  slick,
  slicks = [],
  drift,
  aisPoints = [],
  candidates = [],
  center = [71.30, 19.25], // MapLibre uses [lng, lat]
  zoom = 8.8,
  height = '600px',
  variant = 'default',
  footprintMode = false,
  slickLayerLabel,
  showCoordinates = true,
  compactLegend = false,
  imageryContext = false,
  imageryEnabled,
  onImageryChange,
  focus = null,
  driftReplay = false,
  showLiveCenter = false,
  selectedSlickId = null,
  onSelectSlick,
  onSelectCandidate,
}) => {
  const mapContainer = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [showLayerPanel, setShowLayerPanel] = useState(false);
  const [liveCenter, setLiveCenter] = useState<[number, number]>(center);
  const [localContextImagery, setLocalContextImagery] = useState(imageryContext);
  const arcgisKey = import.meta.env.VITE_ARCGIS_API_KEY?.trim() || null;
  const [worldImageryStatus, setWorldImageryStatus] = useState<'loading' | 'ready' | 'unavailable'>(arcgisKey ? 'loading' : 'unavailable');
  const showContextImagery = imageryEnabled ?? localContextImagery;
  const toggleContextImagery = () => {
    const next = !showContextImagery;
    if (onImageryChange) onImageryChange(next);
    else setLocalContextImagery(next);
  };
  const showContextRef = useRef(showContextImagery);
  showContextRef.current = showContextImagery;
  const updateSourcesRef = useRef<(map: maplibregl.Map) => void>(() => {});
  const updateReplayRef = useRef<(map: maplibregl.Map) => void>(() => {});
  const mapConfigRef = useRef(getMapRuntimeConfig());

  const {
    mapLayers,
    toggleMapLayer,
    selectedCandidateMmsi,
    mapFocusLngLat,
    setMapFocusLngLat,
    openEvidenceDrawer,
    sarOverlayOpacity,
    setSarOverlayOpacity,
    sarOverlayAvailable,
    setSarOverlayAvailable,
    timelineHours,
    gibsLayerId,
    gibsDate,
    gibsOpacity,
  } = useMarinexStore();
  const mapLayersRef = useRef(mapLayers);
  mapLayersRef.current = mapLayers;

  const ensureGibsRasterLayer = (map: maplibregl.Map) => {
    const tileUrl = `/api/v1/earthdata/gibs/tiles/${gibsLayerId}/${gibsDate}/{z}/{x}/{y}.jpg`;
    if (!map.getSource('gibs-src')) {
      map.addSource('gibs-src', {
        type: 'raster',
        tiles: [tileUrl],
        tileSize: 256,
      });
      map.addLayer(
        {
          id: 'gibs-raster',
          type: 'raster',
          source: 'gibs-src',
          paint: { 'raster-opacity': gibsOpacity },
        },
        map.getLayer('slick-fill') ? 'slick-fill' : undefined
      );
    }
    map.setPaintProperty('gibs-raster', 'raster-opacity', gibsOpacity);
    map.setLayoutProperty('gibs-raster', 'visibility', mapLayers.nasaGibsOverlay ? 'visible' : 'none');
  };

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded()) return;
    ensureGibsRasterLayer(map);
  }, [gibsLayerId, gibsDate, gibsOpacity, mapLayers.nasaGibsOverlay]);

  // Combine single slick with slicks list
  const allSlicks = React.useMemo(() => {
    const list = [...slicks];
    if (slick && !list.find((s) => s.id === slick.id)) {
      list.push(slick);
    }
    return list;
  }, [slick, slicks]);

  // Group AIS points by MMSI to form LineStrings
  const vesselTrajectories = React.useMemo(() => {
    const map: { [mmsi: number]: AISPoint[] } = {};
    aisPoints.forEach((p) => {
      const key = p.mmsi ?? 0;
      if (!map[key]) map[key] = [];
      map[key].push(p);
    });
    Object.keys(map).forEach((k) => {
      map[Number(k)].sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime());
    });
    return map;
  }, [aisPoints]);

  const ensureSarRasterLayer = (map: maplibregl.Map) => {
    const cfg = mapConfigRef.current;
    if (!cfg.sarTileTemplate) {
      setSarOverlayAvailable(false);
      return;
    }
    setSarOverlayAvailable(true);
    const sourceId = 'mx-sar-raster';
    if (!map.getSource(sourceId)) {
      const source: maplibregl.RasterSourceSpecification = {
        type: 'raster',
        tiles: [cfg.sarTileTemplate],
        tileSize: 256,
        attribution: 'SAR acquisition overlay (configured provider)',
      };
      if (cfg.sarBounds) {
        source.bounds = cfg.sarBounds;
      }
      map.addSource(sourceId, source);
      const beforeId = map.getLayer('slick-fill') ? 'slick-fill' : undefined;
      map.addLayer(
        {
          id: 'mx-sar-raster-layer',
          type: 'raster',
          source: sourceId,
          paint: { 'raster-opacity': sarOverlayOpacity },
          layout: { visibility: mapLayers.sarRasterOverlay ? 'visible' : 'none' },
        },
        beforeId
      );
    }
  };

  // Initialize Map
  useEffect(() => {
    if (!mapContainer.current || mapRef.current) return;

    const cfg = mapConfigRef.current;
    const style = cfg.styleUrl ?? buildFallbackStyle(cfg);

    const map = new maplibregl.Map({
      container: mapContainer.current,
      style,
      center: center,
      zoom: zoom,
      attributionControl: { compact: true },
      transformRequest: (url) => {
        if (cfg.publicToken && url.includes('mapbox') && !url.includes('access_token=')) {
          const sep = url.includes('?') ? '&' : '?';
          return { url: `${url}${sep}access_token=${cfg.publicToken}` };
        }
        return { url };
      },
    });

    map.addControl(new maplibregl.NavigationControl({ showCompass: true }), 'bottom-right');

    mapRef.current = map;
    if (showLiveCenter) map.on('moveend', () => { const center = map.getCenter(); setLiveCenter([center.lng, center.lat]); });
    map.on('load', () => {
      if (imageryContext && !map.getSource('mx-blue-marble')) {
        map.addSource('mx-blue-marble', { type: 'raster', tiles: ['https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_ShadedRelief_Bathymetry/default/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg'], tileSize: 256, maxzoom: 8, attribution: 'NASA Earth Observatory / NASA GIBS — Blue Marble historical composite' });
        map.addLayer({ id: 'mx-blue-marble-layer', type: 'raster', source: 'mx-blue-marble', layout: { visibility: showContextRef.current ? 'visible' : 'none' } });
        if (arcgisKey) {
          map.addSource('mx-world-imagery', { type: 'raster', tiles: [`https://ibasemaps-api.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}?token=${encodeURIComponent(arcgisKey)}`], tileSize: 256, maxzoom: 23, attribution: 'Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community' });
          map.addLayer({ id: 'mx-world-imagery-layer', type: 'raster', source: 'mx-world-imagery', layout: { visibility: showContextRef.current ? 'visible' : 'none' } });
        }
      }
      updateSourcesRef.current(map);
      updateReplayRef.current(map);
      ensureSarRasterLayer(map);
      ensureGibsRasterLayer(map);
      for (const [id, enabled] of [['slick-fill', mapLayersRef.current.observedSlicks], ['slick-outline', mapLayersRef.current.observedSlicks], ['drift-line', mapLayersRef.current.driftHindcast], ['origin-circle', mapLayersRef.current.inferredOrigin], ['origin-center', mapLayersRef.current.inferredOrigin]] as const) {
        if (map.getLayer(id)) map.setLayoutProperty(id, 'visibility', enabled ? 'visible' : 'none');
      }
    });

    if (imageryContext && arcgisKey) {
      map.on('sourcedata', (event) => {
        if (event.sourceId === 'mx-world-imagery' && event.tile?.state === 'loaded') setWorldImageryStatus('ready');
      });
      map.on('error', (event) => {
        const error = event.error as Error & { url?: string };
        if ((error.url || error.message || '').includes('ibasemaps-api.arcgis.com')) setWorldImageryStatus((current) => current === 'ready' ? current : 'unavailable');
      });
    }

    return () => {
      map.remove();
      mapRef.current = null;
      setSarOverlayAvailable(false);
    };
  }, [setSarOverlayAvailable]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const apply = () => { for (const layer of ['mx-blue-marble-layer', 'mx-world-imagery-layer']) if (map.getLayer(layer)) map.setLayoutProperty(layer, 'visibility', showContextImagery ? 'visible' : 'none'); };
    if (map.getLayer('mx-blue-marble-layer')) apply(); else map.once('load', apply);
    return () => { map.off('load', apply); };
  }, [showContextImagery]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !focus || !focus.center.every(Number.isFinite)) return;
    const move = () => map.flyTo({ center: focus.center, zoom: focus.zoom, essential: false, duration: 1100 });
    if (map.getSource('slicks-src')) move(); else map.once('load', move);
    return () => { map.off('load', move); };
  }, [focus?.revision]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const onClick = (e: maplibregl.MapMouseEvent & { features?: maplibregl.MapGeoJSONFeature[] }) => {
      const feat = e.features?.[0];
      const sid = feat?.properties?.id as string | undefined;
      const target = allSlicks.find((s) => s.id === sid);
      if (target && onSelectSlick) {
        onSelectSlick(target);
        map.flyTo({ center: e.lngLat.toArray() as [number, number], zoom: 9.5, speed: 1.1 });
      }
    };
    const onEnter = () => {
      map.getCanvas().style.cursor = 'pointer';
    };
    const onLeave = () => {
      map.getCanvas().style.cursor = '';
    };
    const bind = () => {
      if (!map.getLayer('slick-fill')) return;
      map.on('click', 'slick-fill', onClick);
      map.on('mouseenter', 'slick-fill', onEnter);
      map.on('mouseleave', 'slick-fill', onLeave);
    };
    if (map.getLayer('slick-fill')) bind(); else map.once('load', bind);
    return () => {
      map.off('load', bind);
      if (map.getLayer('slick-fill')) {
        map.off('click', 'slick-fill', onClick);
        map.off('mouseenter', 'slick-fill', onEnter);
        map.off('mouseleave', 'slick-fill', onLeave);
      }
    };
  }, [allSlicks, onSelectSlick]);

  // Update GeoJSON Sources and Layers whenever data changes
  const updateMapSources = (map: maplibregl.Map) => {
    // 1. Observed Oil Slick Source & Layers
    const slickFeatures = allSlicks.map((s) => ({
      type: 'Feature',
      properties: {
        id: s.id,
        area: s.area_sqkm,
        conf: s.confidence_score,
        detected_at: s.detected_at,
      },
      geometry: s.polygon_geojson ?? s.geometry,
    }));

    const slickSource = map.getSource('slicks-src') as maplibregl.GeoJSONSource;
    if (!slickSource) {
      map.addSource('slicks-src', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: slickFeatures as any },
      });

      // Fill Layer (OBSERVED - Red/Crimson)
      map.addLayer({
        id: 'slick-fill',
        type: 'fill',
        source: 'slicks-src',
        paint: {
          'fill-color': [
            'case',
            ['==', ['get', 'id'], selectedSlickId ?? ''],
            footprintMode ? '#fff39a' : '#35D5F5',
            footprintMode ? '#6dbfe0' : '#1677FF',
          ],
          'fill-opacity': footprintMode ? ['case', ['==', ['get', 'id'], selectedSlickId ?? ''], 0.22, 0.035] : 0.45,
        },
      });

      map.addLayer({
        id: 'slick-outline',
        type: 'line',
        source: 'slicks-src',
        paint: {
          'line-color': [
            'case',
            ['==', ['get', 'id'], selectedSlickId ?? ''],
            footprintMode ? '#fff39a' : '#35D5F5',
            footprintMode ? '#8dd8f0' : '#1455A0',
          ],
          'line-width': ['case', ['==', ['get', 'id'], selectedSlickId ?? ''], 3, 2],
        },
      });
    } else {
      slickSource.setData({ type: 'FeatureCollection', features: slickFeatures as any });
    }

    // 2. Simulated Drift Hindcast & Inferred Origin
    if (drift && slick) {
      const hasMappedOrigin = Array.isArray(drift.probable_origin_centroid) || (drift.origin_centroid_lon != null && drift.origin_centroid_lat != null && (drift.origin_centroid_lon !== 0 || drift.origin_centroid_lat !== 0));
      const originLng = hasMappedOrigin ? drift.probable_origin_centroid?.[0] ?? drift.origin_centroid_lon : undefined;
      const originLat = hasMappedOrigin ? drift.probable_origin_centroid?.[1] ?? drift.origin_centroid_lat : undefined;
      const slickLng = slick.centroid_lon ?? slick.centroid?.[0];
      const slickLat = slick.centroid_lat ?? slick.centroid?.[1];
      const track = drift.trajectory_geometry?.type === 'LineString' && Array.isArray(drift.trajectory_geometry.coordinates) ? drift.trajectory_geometry.coordinates : [];
      const lineCoordinates = track.length >= 2 ? track : [slickLng, slickLat, originLng, originLat].every(Number.isFinite) ? [[slickLng, slickLat], [originLng, originLat]] : [];

      // Trajectory Line
      const driftLineFeature = {
        type: 'Feature',
        properties: { hours: drift.hindcast_duration_hours },
        geometry: {
          type: 'LineString',
          coordinates: lineCoordinates,
        },
      };

      const driftSource = map.getSource('drift-src') as maplibregl.GeoJSONSource;
      if (!driftSource) {
        map.addSource('drift-src', {
          type: 'geojson',
          data: { type: 'FeatureCollection', features: [driftLineFeature as any] },
        });

        map.addLayer({
          id: 'drift-line',
          type: 'line',
          source: 'drift-src',
          paint: {
            'line-color': '#f59e0b',
            'line-width': 2.5,
            'line-dasharray': [3, 2],
          },
        });
      } else {
        driftSource.setData({ type: 'FeatureCollection', features: [driftLineFeature as any] });
      }

      // Inferred Origin Point & Uncertainty Ring
      const originPointFeature = {
        type: 'Feature',
        properties: { radius: drift.origin_uncertainty_radius_km },
        geometry: Number.isFinite(originLng) && Number.isFinite(originLat) ? { type: 'Point', coordinates: [originLng, originLat] } : null,
      };

      const originSource = map.getSource('origin-src') as maplibregl.GeoJSONSource;
      if (!originSource) {
        map.addSource('origin-src', {
          type: 'geojson',
          data: { type: 'FeatureCollection', features: [originPointFeature as any] },
        });

        map.addLayer({
          id: 'origin-circle',
          type: 'circle',
          source: 'origin-src',
          paint: {
            'circle-radius': 24, // approx uncertainty visualization
            'circle-color': '#f59e0b',
            'circle-opacity': 0.25,
            'circle-stroke-color': '#fbbf24',
            'circle-stroke-width': 2,
          },
        });

        map.addLayer({
          id: 'origin-center',
          type: 'circle',
          source: 'origin-src',
          paint: {
            'circle-radius': 6,
            'circle-color': '#fef08a',
            'circle-stroke-color': '#d97706',
            'circle-stroke-width': 2,
          },
        });
      } else {
        originSource.setData({ type: 'FeatureCollection', features: [originPointFeature as any] });
      }
    } else {
      for (const id of ['drift-src', 'origin-src']) {
        const source = map.getSource(id) as maplibregl.GeoJSONSource | undefined;
        source?.setData({ type: 'FeatureCollection', features: [] });
      }
    }

    // 3. Tracked AIS Vessel Trajectories
    const aisLineFeatures = Object.entries(vesselTrajectories).map(([mmsiStr, pts]) => {
      const mmsi = Number(mmsiStr);
      const isCandidate = candidates.find((c) => c.vessel?.mmsi === mmsi);
      const isPrimary = isCandidate?.classification === 'PRIMARY_SUSPECT';
      const isSelected = selectedCandidateMmsi === mmsi;

      return {
        type: 'Feature',
        properties: {
          mmsi,
          isPrimary,
          isSelected,
          color: isPrimary ? '#ef4444' : isSelected ? '#38bdf8' : '#64748b',
        },
        geometry: {
          type: 'LineString',
          coordinates: pts.map((p) => [p.longitude, p.latitude]),
        },
      };
    });

    const aisSource = map.getSource('ais-src') as maplibregl.GeoJSONSource;
    if (!aisSource) {
      map.addSource('ais-src', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: aisLineFeatures as any },
      });

      map.addLayer({
        id: 'ais-lines',
        type: 'line',
        source: 'ais-src',
        paint: {
          'line-color': ['get', 'color'],
          'line-width': ['case', ['get', 'isPrimary'], 3.5, ['get', 'isSelected'], 3.0, 1.8],
          'line-opacity': 0.85,
        },
      });
    } else {
      aisSource.setData({ type: 'FeatureCollection', features: aisLineFeatures as any });
    }

    // 4. Candidate Vessels Positions
    const vesselPointFeatures = Object.entries(vesselTrajectories).map(([mmsiStr, pts]) => {
      const mmsi = Number(mmsiStr);
      const latest = pts[pts.length - 1];
      const cand = candidates.find((c) => c.vessel?.mmsi === mmsi);
      const isPrimary = cand?.classification === 'PRIMARY_SUSPECT';
      const isSelected = selectedCandidateMmsi === mmsi;

      return {
        type: 'Feature',
        properties: {
          mmsi,
          name: cand?.vessel?.vessel_name || `MMSI: ${mmsi}`,
          speed: latest?.speed_over_ground_knots,
          course: latest?.course_over_ground_deg,
          score: cand?.overall_score || 0,
          isPrimary,
          isSelected,
        },
        geometry: {
          type: 'Point',
          coordinates: [latest.longitude, latest.latitude],
        },
      };
    });

    const vesselSource = map.getSource('vessel-points-src') as maplibregl.GeoJSONSource;
    if (!vesselSource) {
      map.addSource('vessel-points-src', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: vesselPointFeatures as any },
      });

      map.addLayer({
        id: 'vessel-points',
        type: 'circle',
        source: 'vessel-points-src',
        paint: {
          'circle-radius': ['case', ['get', 'isPrimary'], 9, 6],
          'circle-color': ['case', ['get', 'isPrimary'], '#ef4444', ['get', 'isSelected'], '#2F6BFF', '#3d5a99'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 1.5,
        },
      });

      // Click event on vessel points
      map.on('click', 'vessel-points', (e: any) => {
        if (!e.features || !e.features[0]) return;
        const props = e.features[0].properties;
        const mmsi = Number(props.mmsi);
        const cand = candidates.find((c) => c.vessel?.mmsi === mmsi);
        if (cand) {
          openEvidenceDrawer(cand);
          if (onSelectCandidate) onSelectCandidate(cand);
        }
      });
    } else {
      vesselSource.setData({ type: 'FeatureCollection', features: vesselPointFeatures as any });
    }

    // 5. Distinct Observed vs Interpolated AIS Breadcrumb Points
    const obsPointFeatures = aisPoints
      .filter((p) => !p.is_interpolated)
      .map((p) => ({
        type: 'Feature',
        properties: {
          mmsi: p.mmsi ?? 0,
          timestamp: p.timestamp,
          sog: p.speed_over_ground_knots ?? p.speed ?? 0,
          kind: 'OBSERVED',
        },
        geometry: { type: 'Point', coordinates: [p.longitude, p.latitude] },
      }));

    const interpPointFeatures = aisPoints
      .filter((p) => Boolean(p.is_interpolated))
      .map((p) => ({
        type: 'Feature',
        properties: {
          mmsi: p.mmsi ?? 0,
          timestamp: p.timestamp,
          method: p.interpolation_method || 'geodesic',
          unc_m: p.position_uncertainty_m ?? 250,
          kind: 'INTERPOLATED',
        },
        geometry: { type: 'Point', coordinates: [p.longitude, p.latitude] },
      }));

    const obsSrc = map.getSource('ais-obs-src') as maplibregl.GeoJSONSource;
    if (!obsSrc) {
      map.addSource('ais-obs-src', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: obsPointFeatures as any },
      });
      map.addLayer({
        id: 'ais-obs-points',
        type: 'circle',
        source: 'ais-obs-src',
        paint: {
          'circle-radius': 3.5,
          'circle-color': '#38bdf8',
          'circle-stroke-color': '#082f49',
          'circle-stroke-width': 1,
        },
      });
      map.on('click', 'ais-obs-points', (e: any) => {
        const f = e.features?.[0];
        if (!f) return;
        const p = f.properties;
        new maplibregl.Popup({ closeButton: true })
          .setLngLat(e.lngLat)
          .setHTML(
            `<div style="font-family:monospace;font-size:11px;color:#e2e8f0;background:#0a101d;padding:6px 8px;border-radius:6px;">
              <strong>OBSERVED AIS</strong><br/>MMSI: ${p.mmsi}<br/>UTC: ${p.timestamp}<br/>SOG: ${Number(p.sog).toFixed(1)} kn
            </div>`
          )
          .addTo(map);
      });
    } else {
      obsSrc.setData({ type: 'FeatureCollection', features: obsPointFeatures as any });
    }

    const interpSrc = map.getSource('ais-interp-src') as maplibregl.GeoJSONSource;
    if (!interpSrc) {
      map.addSource('ais-interp-src', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: interpPointFeatures as any },
      });
      map.addLayer({
        id: 'ais-interp-points',
        type: 'circle',
        source: 'ais-interp-src',
        paint: {
          'circle-radius': 3.5,
          'circle-color': 'rgba(245, 158, 11, 0.15)',
          'circle-stroke-color': '#f59e0b',
          'circle-stroke-width': 1.5,
        },
      });
      map.on('click', 'ais-interp-points', (e: any) => {
        const f = e.features?.[0];
        if (!f) return;
        const p = f.properties;
        new maplibregl.Popup({ closeButton: true })
          .setLngLat(e.lngLat)
          .setHTML(
            `<div style="font-family:monospace;font-size:11px;color:#fde68a;background:#0a101d;padding:6px 8px;border-radius:6px;">
              <strong>INTERPOLATED POSITION</strong><br/>MMSI: ${p.mmsi}<br/>UTC: ${p.timestamp}<br/>Method: ${p.method} (±${p.unc_m} m)
            </div>`
          )
          .addTo(map);
      });
    } else {
      interpSrc.setData({ type: 'FeatureCollection', features: interpPointFeatures as any });
    }
  };

  // Sync data updates
  updateSourcesRef.current = updateMapSources;
  const updateReplay = (map: maplibregl.Map) => {
    if (!driftReplay) return;
    const coords = drift?.trajectory_geometry?.type === 'LineString' ? drift.trajectory_geometry.coordinates : null;
    const start = drift ? Date.parse(drift.start_time) : NaN;
    const end = drift ? Date.parse(drift.end_time) : NaN;
    const hours = Number.isFinite(start) && Number.isFinite(end) ? Math.abs(start - end) / 3600000 : 0;
    let point: number[] | null = null;
    if (drift?.direction?.toUpperCase() === 'HINDCAST' && hours > 0 && Array.isArray(coords) && coords.length >= 2 && coords.every((c: unknown) => Array.isArray(c) && c.length >= 2 && Number.isFinite(c[0]) && Number.isFinite(c[1]))) {
      const position = Math.max(0, Math.min(1, timelineHours / hours)) * (coords.length - 1);
      const lower = Math.floor(position);
      const upper = Math.min(coords.length - 1, lower + 1);
      const fraction = position - lower;
      point = [coords[lower][0] + (coords[upper][0] - coords[lower][0]) * fraction, coords[lower][1] + (coords[upper][1] - coords[lower][1]) * fraction];
    }
    const data = { type: 'FeatureCollection' as const, features: point ? [{ type: 'Feature' as const, properties: {}, geometry: { type: 'Point' as const, coordinates: point } }] : [] };
    const source = map.getSource('mx-replay-src') as maplibregl.GeoJSONSource | undefined;
    if (source) source.setData(data);
    else {
      map.addSource('mx-replay-src', { type: 'geojson', data });
      map.addLayer({ id: 'mx-replay-point', type: 'circle', source: 'mx-replay-src', paint: { 'circle-radius': 7, 'circle-color': '#fff69b', 'circle-stroke-color': '#5c4300', 'circle-stroke-width': 2 } });
    }
    map.setLayoutProperty('mx-replay-point', 'visibility', mapLayers.driftHindcast ? 'visible' : 'none');
  };
  updateReplayRef.current = updateReplay;
  useEffect(() => {
    if (mapRef.current && mapRef.current.getSource('slicks-src')) {
      updateMapSources(mapRef.current);
    }
  }, [allSlicks, drift, aisPoints, candidates, selectedCandidateMmsi, selectedSlickId]);

  useEffect(() => {
    const map = mapRef.current;
    if (map && map.getSource('mx-replay-src')) updateReplay(map);
  }, [drift, driftReplay, timelineHours, mapLayers.driftHindcast]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getLayer('slick-fill')) return;
    if (map.getLayer('slick-fill')) {
      map.setPaintProperty('slick-fill', 'fill-color', [
        'case',
        ['==', ['get', 'id'], selectedSlickId ?? ''],
        footprintMode ? '#fff39a' : '#35D5F5',
        footprintMode ? '#6dbfe0' : '#1677FF',
      ]);
      map.setPaintProperty('slick-outline', 'line-color', [
        'case',
        ['==', ['get', 'id'], selectedSlickId ?? ''],
        footprintMode ? '#fff39a' : '#35D5F5',
        footprintMode ? '#8dd8f0' : '#1455A0',
      ]);
      map.setPaintProperty('slick-outline', 'line-width', ['case', ['==', ['get', 'id'], selectedSlickId ?? ''], 3, 2]);
      if (footprintMode) map.setPaintProperty('slick-fill', 'fill-opacity', ['case', ['==', ['get', 'id'], selectedSlickId ?? ''], 0.22, 0.035]);
    }
  }, [selectedSlickId, footprintMode]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapFocusLngLat) return;
    map.flyTo({ center: mapFocusLngLat, zoom: 9.2, speed: 1.2 });
    setMapFocusLngLat(null);
  }, [mapFocusLngLat, setMapFocusLngLat]);

  // Handle Layer Toggles
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getSource('slicks-src')) return;

    if (map.getLayer('slick-fill')) {
      map.setLayoutProperty('slick-fill', 'visibility', mapLayers.observedSlicks ? 'visible' : 'none');
      map.setLayoutProperty('slick-outline', 'visibility', mapLayers.observedSlicks ? 'visible' : 'none');
    }
    if (map.getLayer('drift-line')) {
      map.setLayoutProperty('drift-line', 'visibility', mapLayers.driftHindcast ? 'visible' : 'none');
    }
    if (map.getLayer('origin-circle')) {
      map.setLayoutProperty('origin-circle', 'visibility', mapLayers.inferredOrigin ? 'visible' : 'none');
      map.setLayoutProperty('origin-center', 'visibility', mapLayers.inferredOrigin ? 'visible' : 'none');
    }
    if (map.getLayer('ais-lines')) {
      map.setLayoutProperty('ais-lines', 'visibility', mapLayers.aisTracks ? 'visible' : 'none');
    }
    if (map.getLayer('ais-obs-points')) {
      map.setLayoutProperty('ais-obs-points', 'visibility', mapLayers.aisTracks ? 'visible' : 'none');
    }
    if (map.getLayer('ais-interp-points')) {
      map.setLayoutProperty('ais-interp-points', 'visibility', mapLayers.aisTracks ? 'visible' : 'none');
    }
    if (map.getLayer('vessel-points')) {
      map.setLayoutProperty('vessel-points', 'visibility', mapLayers.candidateVessels ? 'visible' : 'none');
    }
    if (map.getLayer('mx-sar-raster-layer')) {
      map.setLayoutProperty(
        'mx-sar-raster-layer',
        'visibility',
        mapLayers.sarRasterOverlay ? 'visible' : 'none'
      );
      map.setPaintProperty('mx-sar-raster-layer', 'raster-opacity', sarOverlayOpacity);
    }
  }, [mapLayers, sarOverlayOpacity]);

  // FlyTo selected candidate vessel
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedCandidateMmsi) return;

    const pts = vesselTrajectories[selectedCandidateMmsi];
    if (pts && pts.length > 0) {
      const latest = pts[pts.length - 1];
      map.flyTo({
        center: [latest.longitude, latest.latitude],
        zoom: 10.2,
        speed: 1.2,
        curve: 1.4,
      });
    }
  }, [selectedCandidateMmsi, vesselTrajectories]);

  const shellClass =
    variant === 'command'
      ? 'marinex-map relative w-full h-full overflow-hidden bg-[#05070B]'
      : 'marinex-map relative w-full rounded-2xl overflow-hidden border border-mx-border bg-[#060b13] shadow-2xl';

  return (
    <div className={shellClass}>
      {/* Tactical GIS View Header Ticker */}
      <div className="map-info absolute top-4 left-4 z-10 flex items-center gap-3 bg-white/95 backdrop-blur-md border border-mx-border/80 px-3.5 py-1.5 rounded-xl shadow-xl font-mono text-xs">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          <span className="font-bold text-mx-text tracking-wider uppercase">
            {showLiveCenter ? 'Map center' : 'Map workspace'}
          </span>
        </div>
        {showCoordinates && <span className="map-info-coordinates text-mx-primary font-semibold">
          {(showLiveCenter ? liveCenter[1] : (slick?.centroid?.[1] ?? scene?.latitude ?? center[1])).toFixed(2)}°,{' '}
          {(showLiveCenter ? liveCenter[0] : (slick?.centroid?.[0] ?? scene?.longitude ?? center[0])).toFixed(2)}°
        </span>}
        {slick && <span className="map-info-category"><CategoryBadge category={slick.detection_method?.toUpperCase().includes('MOCK') ? 'DEMO_DATA' : 'OBSERVED'} size="xs" /></span>}
      </div>

      {/* Layer Control Button */}
      <div className="map-layer-control absolute top-4 right-4 z-10">
        <button
          onClick={() => setShowLayerPanel(!showLayerPanel)}
          className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-white/95 hover:bg-mx-panel border border-mx-border/80 text-xs font-mono font-bold text-mx-text shadow-xl backdrop-blur-md transition-colors"
        >
          <Layers className="w-4 h-4 text-mx-primary" />
          <span>LAYERS</span>
        </button>

        {showLayerPanel && (
          <div className="absolute right-0 mt-2 w-64 bg-mx-bg border border-mx-border/80 rounded-2xl p-3.5 shadow-2xl space-y-2.5 backdrop-blur-md z-30">
            <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary font-bold block mb-1">
              GEOSPATIAL LAYERS
            </span>

            {imageryContext && <button type="button" aria-pressed={showContextImagery} onClick={toggleContextImagery} className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"><span>Satellite context imagery</span>{showContextImagery ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}</button>}
            {imageryContext && <p className="text-[10px] text-mx-muted px-2">{!arcgisKey ? 'NASA Blue Marble fallback. Add an ArcGIS key for sharper Esri imagery.' : worldImageryStatus === 'ready' ? 'Esri World Imagery loaded. Coverage and detail vary by location.' : worldImageryStatus === 'loading' ? 'Loading Esri imagery; NASA fallback underneath.' : 'Esri imagery unavailable; NASA fallback underneath.'}</p>}

            <button
              onClick={() => toggleMapLayer('observedSlicks')}
              className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
            >
              <span className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-red-500" />
                {slickLayerLabel || (footprintMode ? 'Scene footprints' : 'OBSERVED Slicks')}
              </span>
              {mapLayers.observedSlicks ? <Eye className="w-4 h-4 text-mx-primary" /> : <EyeOff className="w-4 h-4 text-slate-600" />}
            </button>

            <button
              onClick={() => toggleMapLayer('driftHindcast')}
              className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
            >
              <span className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-amber-500" />
                SIMULATED Hindcast
              </span>
              {mapLayers.driftHindcast ? <Eye className="w-4 h-4 text-mx-primary" /> : <EyeOff className="w-4 h-4 text-slate-600" />}
            </button>

            <button
              onClick={() => toggleMapLayer('inferredOrigin')}
              className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
            >
              <span className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-yellow-400" />
                INFERRED Origin
              </span>
              {mapLayers.inferredOrigin ? <Eye className="w-4 h-4 text-mx-primary" /> : <EyeOff className="w-4 h-4 text-slate-600" />}
            </button>

            <button
              onClick={() => toggleMapLayer('aisTracks')}
              className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
            >
              <span className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-blue-400" />
                TRACKED AIS Paths
              </span>
              {mapLayers.aisTracks ? <Eye className="w-4 h-4 text-mx-primary" /> : <EyeOff className="w-4 h-4 text-slate-600" />}
            </button>

            <button
              onClick={() => toggleMapLayer('candidateVessels')}
              className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
            >
              <span className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-mx-primary" />
                CANDIDATE Vessels
              </span>
              {mapLayers.candidateVessels ? <Eye className="w-4 h-4 text-mx-accent" /> : <EyeOff className="w-4 h-4 text-mx-muted" />}
            </button>

            <button
              type="button"
              onClick={() => toggleMapLayer('nasaGibsOverlay')}
              className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
            >
              <span className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                NASA GIBS context (not SAR)
              </span>
              {mapLayers.nasaGibsOverlay ? <Eye className="w-4 h-4 text-mx-primary" /> : <EyeOff className="w-4 h-4 text-mx-muted" />}
            </button>

            <div className="pt-2 border-t border-mx-border space-y-2">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">SAR acquisition raster</span>
              {sarOverlayAvailable ? (
                <>
                  <button
                    type="button"
                    onClick={() => toggleMapLayer('sarRasterOverlay')}
                    className="flex items-center justify-between w-full text-xs font-mono text-mx-text hover:bg-mx-bg/80 p-2 rounded-lg"
                  >
                    <span>Overlay visibility</span>
                    {mapLayers.sarRasterOverlay ? (
                      <Eye className="w-4 h-4 text-mx-accent" />
                    ) : (
                      <EyeOff className="w-4 h-4 text-mx-muted" />
                    )}
                  </button>
                  <div className="px-2">
                    <label className="text-[10px] text-mx-muted flex justify-between">
                      <span>Opacity</span>
                      <span>{Math.round(sarOverlayOpacity * 100)}%</span>
                    </label>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={sarOverlayOpacity}
                      onChange={(e) => setSarOverlayOpacity(parseFloat(e.target.value))}
                      className="w-full accent-mx-accent"
                    />
                  </div>
                  <p className="text-[9px] text-mx-muted px-2">Not basemap — configured Sentinel/acquisition tiles only.</p>
                </>
              ) : (
                <p className="text-[9px] text-mx-muted px-2">
                  UNAVAILABLE — set VITE_SAR_TILE_URL_TEMPLATE in frontend/.env (see .env.example).
                </p>
              )}
            </div>
          </div>
        )}
      </div>

      {imageryContext && showContextImagery && <div className="map-context-credit">{arcgisKey && worldImageryStatus === 'ready' ? <><a href="https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9" target="_blank" rel="noreferrer">Esri World Imagery</a> · context, not SAR</> : <><a href="https://earthobservatory.nasa.gov/features/BlueMarble" target="_blank" rel="noreferrer">NASA Blue Marble</a> · {arcgisKey && worldImageryStatus === 'loading' ? 'Esri loading' : 'fallback'} · not SAR</>}</div>}

      {/* Map Legend Overlay (Bottom Left) */}
      <div className="absolute bottom-4 left-4 z-10 bg-white/95 backdrop-blur-md border border-mx-border/80 p-3 rounded-xl shadow-xl font-mono text-[10px] space-y-1.5 hidden sm:block">
        <span className="text-mx-muted uppercase tracking-widest font-bold block mb-1">
          {compactLegend ? 'MAP LAYER' : footprintMode ? 'CATALOGUE LAYER' : 'EVIDENTIARY DOMAINS'}
        </span>
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-sm" style={{ backgroundColor: footprintMode ? '#8dd8f0' : '#1677FF' }} />
          <span className="text-mx-text">{slickLayerLabel || (footprintMode ? 'Sentinel-1 scene footprint' : slick?.detection_method?.toUpperCase().includes('MOCK') ? 'DEMO — synthetic slick' : 'OBSERVED — SAR Oil Slick')}</span>
        </div>
        {!footprintMode && !compactLegend && <>
        {driftReplay && drift && <div className="flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-full bg-yellow-200 border border-yellow-700" /><span className="text-mx-text">SIMULATED — replay position</span></div>}
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-0.5 bg-amber-400 border-b border-dashed" />
          <span className="text-mx-text">SIMULATED — Drift Hindcast Vector</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full border border-dashed border-yellow-400 bg-yellow-500/20" />
          <span className="text-mx-text">INFERRED — Probable Discharge Origin</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-0.5 bg-blue-400" />
          <span className="text-mx-text">TRACKED — AIS Vessel Trajectory</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full bg-mx-primary border border-white" />
          <span className="text-mx-text">CANDIDATE — Prioritized Vessel Marker</span>
        </div>
        </>}
      </div>

      {/* MapLibre DOM Container */}
      <div
        ref={mapContainer}
        style={{ height: variant === 'command' && height === '100%' ? '100%' : height, width: '100%', minHeight: variant === 'command' ? 280 : undefined }}
        className={variant === 'command' ? 'absolute inset-0' : undefined}
      />
    </div>
  );
};
