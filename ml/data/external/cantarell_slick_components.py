"""
Train-split slick component audit (connected components). Thresholds fit on TRAIN only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ml.evaluation.external.cantarell2020 import CantarellSample, load_split

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None


@dataclass(frozen=True)
class SlickComponent:
    image_id: str
    component_id: int
    area_px: int
    bbox_h: int
    bbox_w: int
    aspect_ratio: float
    fg_coverage: float
    category: str


def _aspect(h: int, w: int) -> float:
    return float(max(h, w) / max(min(h, w), 1))


def extract_components_from_mask(mask_u8: np.ndarray, image_id: str) -> List[Dict[str, Any]]:
    if ndimage is None:
        raise RuntimeError("scipy required for component audit")
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[:, :, 0]
    fg = (mask_u8 > 0).astype(np.uint8)
    labeled, n = ndimage.label(fg)
    h_img, w_img = fg.shape
    scene_fg = float(fg.mean())
    rows: List[Dict[str, Any]] = []
    for lab in range(1, n + 1):
        ys, xs = np.where(labeled == lab)
        area = int(len(ys))
        bh = int(ys.max() - ys.min() + 1) if area else 0
        bw = int(xs.max() - xs.min() + 1) if area else 0
        rows.append(
            {
                "image_id": image_id,
                "component_id": lab,
                "area_px": area,
                "bbox_h": bh,
                "bbox_w": bw,
                "aspect_ratio": _aspect(bh, bw),
                "fg_coverage": area / float(h_img * w_img),
                "scene_fg_fraction": scene_fg,
            }
        )
    return rows


def fit_category_thresholds(components: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not components:
        return {"small_area_px_max": 500, "thin_aspect_min": 4.0, "sparse_scene_fg_max": 0.005}
    areas = np.array([c["area_px"] for c in components], dtype=np.float64)
    aspects = np.array([c["aspect_ratio"] for c in components], dtype=np.float64)
    small_max = int(max(np.percentile(areas, 25), 50))
    thin_ar = float(max(np.percentile(aspects, 75), 3.5))
    thin_area_cap = int(np.percentile(areas, 50))
    return {
        "small_area_px_max": small_max,
        "thin_aspect_min": thin_ar,
        "thin_area_px_max": thin_area_cap,
        "sparse_scene_fg_max": 0.005,
        "large_scene_fg_min": 0.05,
        "n_components": len(components),
        "area_p25": float(np.percentile(areas, 25)),
        "area_p50": float(np.percentile(areas, 50)),
        "area_p75": float(np.percentile(areas, 75)),
    }


def label_component(c: Dict[str, Any], thr: Dict[str, Any]) -> str:
    tags: List[str] = []
    if c["area_px"] <= thr["small_area_px_max"]:
        tags.append("small")
    if c["aspect_ratio"] >= thr["thin_aspect_min"] and c["area_px"] <= thr["thin_area_px_max"]:
        tags.append("thin")
    if c["scene_fg_fraction"] <= thr["sparse_scene_fg_max"]:
        tags.append("sparse_scene")
    if c["scene_fg_fraction"] >= thr.get("large_scene_fg_min", 0.05):
        tags.append("large_scene")
    if not tags:
        tags.append("medium")
    return "|".join(tags)


def audit_train_split(dataset_root: Path) -> Dict[str, Any]:
    train = load_split(dataset_root, "train")
    components: List[Dict[str, Any]] = []
    per_image: List[Dict[str, Any]] = []
    for s in train:
        m = np.array(Image.open(s.mask_path))
        comps = extract_components_from_mask(m, s.sample_id)
        per_image.append(
            {
                "image_id": s.sample_id,
                "n_components": len(comps),
                "scene_fg_fraction": float((m > 0).mean()) if m.size else 0.0,
            }
        )
        components.extend(comps)
    thr = fit_category_thresholds(components)
    for c in components:
        c["category"] = label_component(c, thr)
    counts: Dict[str, int] = {}
    for c in components:
        for part in c["category"].split("|"):
            counts[part] = counts.get(part, 0) + 1
    return {
        "split": "train",
        "n_images": len(train),
        "n_components": len(components),
        "thresholds_train_only": thr,
        "category_counts": counts,
        "components": components,
        "per_image_summary": per_image,
    }


def tile_component_flags(
    mask_full: np.ndarray,
    win,
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """Flags for a tile window against train-fitted thresholds."""
    patch = mask_full[win.y0 : win.y1, win.x0 : win.x1]
    if win.pad_bottom or win.pad_right:
        patch = np.pad(patch, ((0, win.pad_bottom), (0, win.pad_right)), mode="constant")
    comps = extract_components_from_mask(patch, "tile")
    n_small = sum(1 for c in comps if c["area_px"] <= thresholds["small_area_px_max"])
    n_thin = sum(
        1
        for c in comps
        if c["aspect_ratio"] >= thresholds["thin_aspect_min"] and c["area_px"] <= thresholds["thin_area_px_max"]
    )
    fg_frac = float((patch > 0).mean())
    return {
        "n_components": len(comps),
        "n_small": n_small,
        "n_thin": n_thin,
        "has_fg": bool((patch > 0).any()),
        "fg_fraction": fg_frac,
        "component_ids": [c["component_id"] for c in comps],
    }
