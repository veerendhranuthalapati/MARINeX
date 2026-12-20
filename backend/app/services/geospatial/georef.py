"""
Geospatial Raster Transform, CRS Validation, and Mask-to-Polygon Conversion (Phase 3).

Reads GeoTIFF affine transforms and GeoKeys via `tifffile` without requiring GDAL/rasterio,
supports optional `pyproj` when installed, and converts pixel-space masks into
geodesic WGS84 GeoJSON while preserving the raw pixel-space polygon separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box, mapping
from shapely.ops import unary_union, transform

from app.utils.geo import (
    calculate_polygon_geodesic_area_km2,
    calculate_polygon_perimeter_km,
)


@dataclass
class GeoTransformInfo:
    georeferenced: bool
    crs: Optional[str]
    affine: Optional[List[float]]  # [a, b, c, d, e, f]: x = a*col + b*row + c, y = d*col + e*row + f
    pixel_spacing_m: Optional[float]
    width_px: Optional[int] = None
    height_px: Optional[int] = None
    error: Optional[str] = None


def extract_geotiff_transform(tif_path: Path) -> GeoTransformInfo:
    """Extract GeoTIFF affine transform and EPSG CRS code via tifffile."""
    if not tif_path.is_file():
        return GeoTransformInfo(False, None, None, None, error="file_not_found")
    try:
        import tifffile
    except ImportError:
        return GeoTransformInfo(False, None, None, None, error="tifffile_not_installed")

    try:
        with tifffile.TiffFile(str(tif_path)) as tf:
            page = tf.pages[0]
            shape = tf.series[0].shape
            h = int(shape[0]) if len(shape) >= 2 else None
            w = int(shape[1]) if len(shape) >= 2 else None
            if len(shape) == 3 and shape[0] in (1, 2) and shape[1] > shape[2]:
                h, w = int(shape[1]), int(shape[2])

            meta = tf.geotiff_metadata or {}
            model_type = meta.get("GTModelTypeGeoKey")
            if model_type == 1:
                epsg = meta.get("ProjectedCSTypeGeoKey")
            elif model_type == 2:
                epsg = meta.get("GeographicTypeGeoKey")
            elif model_type is None:
                epsg = meta.get("ProjectedCSTypeGeoKey") or meta.get("GeographicTypeGeoKey")
            else:
                epsg = None
            crs = f"EPSG:{int(epsg)}" if epsg and int(epsg) != 32767 else None

            affine: Optional[List[float]] = None
            if "ModelTransformation" in meta:
                mt = meta["ModelTransformation"]
                # 4x4 matrix: row0 = [a, b, 0, c], row1 = [d, e, 0, f]
                affine = [
                    float(mt[0][0]), float(mt[0][1]), float(mt[0][3]),
                    float(mt[1][0]), float(mt[1][1]), float(mt[1][3]),
                ]
            elif "ModelPixelScale" in meta and "ModelTiepoint" in meta:
                sx, sy = float(meta["ModelPixelScale"][0]), float(meta["ModelPixelScale"][1])
                tp = meta["ModelTiepoint"]
                i, j, _k, x0, y0, _z = [float(v) for v in tp[:6]]
                c = x0 - i * sx
                f = y0 + j * sy
                affine = [sx, 0.0, c, 0.0, -sy, f]

            if not affine or not crs:
                return GeoTransformInfo(
                    False, crs, affine, None, width_px=w, height_px=h,
                    error="missing_geotiff_crs_or_transform",
                )

            # Estimate pixel spacing in meters
            px_scale = math.hypot(affine[0], affine[3])
            if crs == "EPSG:4326":
                mean_lat = affine[5] + (affine[4] * (h or 0) * 0.5)
                spacing_m = px_scale * 111132.0 * max(0.2, math.cos(math.radians(mean_lat)))
            else:
                spacing_m = px_scale  # projected meters assumed

            return GeoTransformInfo(
                georeferenced=True,
                crs=crs,
                affine=affine,
                pixel_spacing_m=round(spacing_m, 3),
                width_px=w,
                height_px=h,
            )
    except Exception as exc:
        return GeoTransformInfo(False, None, None, None, error=str(exc))


def pixel_to_crs(col: float, row: float, affine: List[float]) -> Tuple[float, float]:
    a, b, c, d, e, f = affine
    return a * col + b * row + c, d * col + e * row + f


def transform_xy_to_wgs84(x: float, y: float, crs: str) -> Tuple[float, float]:
    """Transform (x, y) in `crs` to WGS84 (lon, lat)."""
    if crs.upper() in ("EPSG:4326", "WGS84", "OGC:CRS84"):
        if not (-180.0 <= x <= 180.0 and -90.0 <= y <= 90.0):
            raise ValueError(f"Coordinates ({x}, {y}) out of WGS84 range")
        return float(x), float(y)
    try:
        from pyproj import Transformer  # type: ignore

        tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(x, y)
        return float(lon), float(lat)
    except ImportError as exc:
        raise ValueError(f"CRS '{crs}' requires pyproj for reprojection to EPSG:4326") from exc


def mask_to_polygons(
    binary_mask: np.ndarray,
    *,
    affine: Optional[List[float]] = None,
    crs: Optional[str] = None,
    min_pixels: int = 4,
) -> Dict[str, Any]:
    """
    Extract pixel-space polygons and (when affine+crs valid) WGS84 GeoJSON polygons
    from a 2D binary mask without inventing geographic coordinates.
    """
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask_u8.ndim != 2:
        raise ValueError("binary_mask must be two-dimensional")
    # Build pixel-edge rectangles from horizontal runs. Their union preserves
    # holes, islands and exact foreground pixel area without a GDAL dependency.
    runs = []
    for row, values in enumerate(mask_u8):
        edges = np.diff(np.pad(values.astype(np.int8), (1, 1)))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            runs.append(box(int(start), row, int(end), row + 1))
    merged = unary_union(runs) if runs else None

    px_polys: List[Polygon] = []
    geo_polys: List[Polygon] = []
    georeferenced = bool(affine and crs)

    components = ([merged] if merged and merged.geom_type == "Polygon" else list(merged.geoms) if merged else [])
    for poly_px in components:
        if poly_px.is_empty or poly_px.area < min_pixels:
            continue
        px_polys.append(poly_px)

        if georeferenced and affine and crs:
            def to_wgs84(x, y, z=None):
                return transform_xy_to_wgs84(*pixel_to_crs(x, y, affine), crs)

            poly_g = transform(to_wgs84, poly_px)
            if not poly_g.is_valid:
                poly_g = poly_g.buffer(0)
            if not poly_g.is_empty:
                geo_polys.append(poly_g)

    pixel_geom = (
        mapping(px_polys[0]) if len(px_polys) == 1
        else (mapping(unary_union(px_polys)) if px_polys else None)
    )
    geo_geom = (
        mapping(geo_polys[0]) if len(geo_polys) == 1
        else (mapping(MultiPolygon(geo_polys)) if len(geo_polys) > 1 else None)
    )

    area_km2 = None
    perim_km = None
    centroid = None
    bbox = None
    if geo_polys:
        union_g = unary_union(geo_polys)
        c = union_g.centroid
        centroid = [round(c.x, 6), round(c.y, 6)]
        bbox = [round(v, 6) for v in union_g.bounds]
        area_km2 = round(
            sum(calculate_polygon_geodesic_area_km2([[x, y] for x, y in p.exterior.coords]) - sum(calculate_polygon_geodesic_area_km2([[x, y] for x, y in ring.coords]) for ring in p.interiors) for p in geo_polys),
            4,
        )
        perim_km = round(
            sum(calculate_polygon_perimeter_km([[x, y] for x, y in p.exterior.coords]) + sum(calculate_polygon_perimeter_km([[x, y] for x, y in ring.coords]) for ring in p.interiors) for p in geo_polys),
            4,
        )

    return {
        "georeferenced": georeferenced and bool(geo_polys),
        "crs": "EPSG:4326" if (georeferenced and geo_polys) else None,
        "pixel_geometry": pixel_geom,
        "geometry_geojson": geo_geom,
        "fragment_count": len(px_polys),
        "fragment_geometries": [mapping(p) for p in geo_polys],
        "centroid": centroid,
        "bounding_box": bbox,
        "area_km2": area_km2,
        "perimeter_km": perim_km,
    }
