"""
Connected-component analysis on binary oil masks (pixel space).

Preserves raw mask; produces per-component metrics without mutating inputs.
Physical units are emitted only when pixel_spacing_m is provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None


@dataclass
class MaskComponentMetrics:
    component_id: int
    pixel_area: int
    pixel_centroid_xy: Tuple[float, float]
    pixel_bbox_xyxy: Tuple[int, int, int, int]
    perimeter_pixels: float
    major_axis_pixels: float
    minor_axis_pixels: float
    orientation_deg: float
    elongation: float
    compactness: float
    physical_area_m2: Optional[float]
    limitations: List[str]


@dataclass
class MaskCharacterizationResult:
    connected_component_count: int
    components: List[MaskComponentMetrics]
    raw_pixel_area: int
    postprocess_pixel_area: Optional[int]
    georeferencing_status: str
    measurement_quality: str
    limitations: List[str]


def _perimeter_4conn(component_mask: np.ndarray) -> float:
    """4-neighbour perimeter length in pixel units."""
    if component_mask.sum() == 0:
        return 0.0
    eroded = ndimage.binary_erosion(component_mask)
    border = component_mask & ~eroded
    return float(border.sum())


def _pca_axes(component_mask: np.ndarray) -> Tuple[float, float, float]:
    ys, xs = np.nonzero(component_mask)
    if len(xs) < 2:
        return 1.0, 1.0, 0.0
    coords = np.column_stack([xs.astype(float), ys.astype(float)])
    cov = np.cov(coords.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    major = 2.0 * math.sqrt(max(evals[0], 1e-9))
    minor = 2.0 * math.sqrt(max(evals[1], 1e-9))
    vec = evecs[:, order[0]]
    orientation = math.degrees(math.atan2(vec[0], -vec[1])) % 180.0
    return major, minor, orientation


def characterize_binary_mask(
    binary_mask: np.ndarray,
    *,
    pixel_spacing_m: Optional[float] = None,
    min_component_pixels: int = 1,
    affine_transform: Optional[Tuple[float, float, float, float, float, float]] = None,
    crs: Optional[str] = None,
) -> MaskCharacterizationResult:
    """
    Analyze a 2D binary mask (1 = oil, 0 = background).

    ``affine_transform`` and ``crs`` are accepted for provenance; physical area
    still requires ``pixel_spacing_m`` (square pixels assumed).
    """
    if ndimage is None:
        raise RuntimeError("scipy.ndimage required for mask characterization")

    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be 2-D")
    mask = (binary_mask > 0).astype(np.uint8)
    limitations: List[str] = []
    geo_status = "NON_GEOLOCATED"
    if affine_transform is not None and crs:
        geo_status = "GEOREFERENCED_AFFINE_AVAILABLE"
    elif affine_transform is not None:
        geo_status = "AFFINE_WITHOUT_CRS"

    labeled, n_labels = ndimage.label(mask)
    components: List[MaskComponentMetrics] = []

    for label_id in range(1, n_labels + 1):
        comp = labeled == label_id
        px_area = int(comp.sum())
        if px_area < min_component_pixels:
            continue
        ys, xs = np.nonzero(comp)
        cx = float(xs.mean())
        cy = float(ys.mean())
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
        perim = _perimeter_4conn(comp)
        major, minor, orient = _pca_axes(comp)
        elong = major / minor if minor > 1e-6 else 0.0
        compact = (4.0 * math.pi * px_area) / (perim ** 2) if perim > 0 else 0.0
        phys: Optional[float] = None
        comp_limits: List[str] = []
        if pixel_spacing_m is not None and pixel_spacing_m > 0:
            phys = float(px_area * pixel_spacing_m * pixel_spacing_m)
        else:
            comp_limits.append("physical_area_m2_unavailable_without_pixel_spacing")
        components.append(
            MaskComponentMetrics(
                component_id=len(components) + 1,
                pixel_area=px_area,
                pixel_centroid_xy=(cx, cy),
                pixel_bbox_xyxy=(xmin, ymin, xmax, ymax),
                perimeter_pixels=perim,
                major_axis_pixels=major,
                minor_axis_pixels=minor,
                orientation_deg=orient,
                elongation=elong,
                compactness=min(1.0, compact),
                physical_area_m2=phys,
                limitations=comp_limits,
            )
        )

    if not pixel_spacing_m:
        limitations.append("pixel_metrics_only_no_physical_units")
    quality = "GOOD" if components else "EMPTY_MASK"

    return MaskCharacterizationResult(
        connected_component_count=len(components),
        components=components,
        raw_pixel_area=int(mask.sum()),
        postprocess_pixel_area=None,
        georeferencing_status=geo_status,
        measurement_quality=quality,
        limitations=limitations,
    )


def result_to_dict(result: MaskCharacterizationResult) -> Dict[str, Any]:
    return {
        "connected_component_count": result.connected_component_count,
        "raw_pixel_area": result.raw_pixel_area,
        "georeferencing_status": result.georeferencing_status,
        "measurement_quality": result.measurement_quality,
        "limitations": result.limitations,
        "components": [
            {
                "component_id": c.component_id,
                "pixel_area": c.pixel_area,
                "pixel_centroid_xy": list(c.pixel_centroid_xy),
                "pixel_bbox_xyxy": list(c.pixel_bbox_xyxy),
                "perimeter_pixels": c.perimeter_pixels,
                "major_axis_pixels": c.major_axis_pixels,
                "minor_axis_pixels": c.minor_axis_pixels,
                "orientation_deg": c.orientation_deg,
                "elongation": c.elongation,
                "compactness": c.compactness,
                "physical_area_m2": c.physical_area_m2,
                "limitations": c.limitations,
            }
            for c in result.components
        ],
    }