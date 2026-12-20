/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_URL?: string;
  readonly VITE_MAP_STYLE_URL?: string;
  readonly VITE_MAP_PUBLIC_TOKEN?: string;
  readonly VITE_CARTO_API_KEY?: string;
  readonly VITE_CARTO_RASTER_TILES?: string;
  readonly VITE_ARCGIS_API_KEY?: string;
  readonly VITE_SAR_TILE_URL_TEMPLATE?: string;
  readonly VITE_SAR_TILE_BOUNDS?: string;
  readonly VITE_SKIP_INTRO?: string;
  readonly VITE_LEGACY_UI?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
