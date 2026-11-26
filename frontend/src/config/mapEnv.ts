/**
 * MapLibre basemap + optional SAR raster overlay (env-driven).
 * See frontend/.env.example for configuration.
 */
import type { StyleSpecification } from 'maplibre-gl';

export interface MapRuntimeConfig {
  /** Full MapLibre style JSON URL, or empty to use built-in fallback. */
  styleUrl: string | null;
  /** Public token for providers that require it (Mapbox, etc.). Never commit secrets. */
  publicToken: string | null;
  /**
   * Raster tile URL template for optional SAR/acquisition overlay, e.g.
   * https://example.com/tiles/{z}/{x}/{y}.png
   */
  sarTileTemplate: string | null;
  /** Optional WGS84 bounds [west, south, east, north] for SAR tiles. */
  sarBounds: [number, number, number, number] | null;
  fallbackRasterTiles: string[];
  fallbackAttribution: string;
}

const CARTO_DARK = [
  'https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png',
  'https://b.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png',
  'https://c.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png',
];

function parseBounds(raw: string | undefined): [number, number, number, number] | null {
  if (!raw?.trim()) return null;
  const parts = raw.split(',').map((n) => Number(n.trim()));
  if (parts.length !== 4 || parts.some((n) => !Number.isFinite(n))) return null;
  return parts as [number, number, number, number];
}

function withMapboxToken(url: string, token: string | null): string {
  if (!token || url.includes('access_token=')) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}access_token=${token}`;
}

function withCartoKey(url: string, key: string | null): string {
  if (!key || url.includes('key=')) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}key=${encodeURIComponent(key)}`;
}

const CARTO_DARK_MATTER_STYLE =
  'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';

export function getMapRuntimeConfig(): MapRuntimeConfig {
  const styleUrlRaw = import.meta.env.VITE_MAP_STYLE_URL?.trim() || null;
  const mapboxToken = import.meta.env.VITE_MAP_PUBLIC_TOKEN?.trim() || null;
  const cartoKey =
    import.meta.env.VITE_CARTO_API_KEY?.trim() ||
    import.meta.env.VITE_MAP_PUBLIC_TOKEN?.trim() ||
    null;
  const rasterTemplate = import.meta.env.VITE_CARTO_RASTER_TILES?.trim() || null;
  const sarTileTemplate = import.meta.env.VITE_SAR_TILE_URL_TEMPLATE?.trim() || null;
  const sarBounds = parseBounds(import.meta.env.VITE_SAR_TILE_BOUNDS);

  let styleUrl =
    styleUrlRaw ||
    (cartoKey ? CARTO_DARK_MATTER_STYLE : null);
  if (styleUrl && mapboxToken && styleUrl.includes('mapbox')) {
    styleUrl = withMapboxToken(styleUrl, mapboxToken);
  } else if (styleUrl && cartoKey && styleUrl.includes('cartocdn.com')) {
    styleUrl = withCartoKey(styleUrl, cartoKey);
  }

  let fallbackRasterTiles = [...CARTO_DARK];
  let fallbackAttribution =
    'Basemap: Carto — not live Sentinel-1. Configure VITE_MAP_STYLE_URL or VITE_CARTO_API_KEY.';

  if (rasterTemplate) {
    const tile = cartoKey ? withCartoKey(rasterTemplate, cartoKey) : rasterTemplate;
    fallbackRasterTiles = [tile];
    fallbackAttribution = 'Basemap: Carto raster (configured) — not Sentinel-1 SAR.';
  }

  return {
    styleUrl,
    publicToken: cartoKey || mapboxToken,
    sarTileTemplate,
    sarBounds,
    fallbackRasterTiles,
    fallbackAttribution,
  };
}

export function buildFallbackStyle(config: MapRuntimeConfig): StyleSpecification {
  return {
    version: 8,
    sources: {
      'mx-fallback-basemap': {
        type: 'raster',
        tiles: config.fallbackRasterTiles,
        tileSize: 256,
        attribution: config.fallbackAttribution,
      },
    },
    layers: [
      {
        id: 'mx-fallback-basemap-layer',
        type: 'raster',
        source: 'mx-fallback-basemap',
        minzoom: 0,
        maxzoom: 20,
      },
    ],
  };
}
