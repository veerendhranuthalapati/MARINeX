import type { OilSlick } from '../types';

/** MapLibre order: [longitude, latitude]. Returns null when not georeferenced. */
export function slickLngLat(slick: OilSlick): [number, number] | null {
  if (slick.centroid_lon != null && slick.centroid_lat != null) {
    return [slick.centroid_lon, slick.centroid_lat];
  }
  const c = slick.centroid;
  if (Array.isArray(c) && c.length >= 2) {
    const a = Number(c[0]);
    const b = Number(c[1]);
    if (Number.isFinite(a) && Number.isFinite(b)) {
      if (Math.abs(a) <= 90 && Math.abs(b) > 90) return [b, a];
      if (Math.abs(b) <= 90 && Math.abs(a) > 90) return [a, b];
      return [a, b];
    }
  }
  const geom = slick.geometry ?? slick.polygon_geojson;
  if (geom?.type === 'Point' && Array.isArray(geom.coordinates)) {
    const coords = geom.coordinates as unknown as number[];
    const [lng, lat] = coords;
    if (Number.isFinite(lng) && Number.isFinite(lat)) return [lng, lat];
  }
  return null;
}

export function slicksToGlobeDegrees(slicks: OilSlick[]): Array<{ id: string; lat: number; lng: number }> {
  return slicks
    .map((s) => {
      const ll = slickLngLat(s);
      if (!ll) return null;
      return { id: s.id, lng: ll[0], lat: ll[1] };
    })
    .filter((x): x is { id: string; lat: number; lng: number } => x != null);
}

/** ECEF unit vector for a lat/lng marker on a unit sphere. */
export function latLngToUnitVector(lat: number, lng: number): [number, number, number] {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lng + 180) * (Math.PI / 180);
  const x = -(Math.sin(phi) * Math.cos(theta));
  const z = Math.sin(phi) * Math.sin(theta);
  const y = Math.cos(phi);
  return [x, y, z];
}
