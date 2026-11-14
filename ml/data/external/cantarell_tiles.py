"""
Cantarell 800x600 scene -> 256x256 training tiles (overlap-aware extraction).

Mask semantics: SEA=0, SLICK=values >0 (1 or 2). Not SOS mask>=200 policy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple  # noqa: F401 Tuple used in returns

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.data.sos.sentinel_vv import preprocess_image_array
from ml.evaluation.external.cantarell2020 import (
    CantarellSample,
    EXPECTED_HEIGHT,
    EXPECTED_WIDTH,
    default_dataset_root,
    load_mask_binary,
    load_sar_uint8_vv,
    load_split,
)
from ml.evaluation.external.tiling import TileWindow, extract_tile_padded, iter_tile_windows

TILE_SIZE = 256
OVERLAP = 64
MASK_POLICY_CANTARELL = "positive_if_gt0_v1"


def scene_group_id(sample_id: str) -> str:
    """Parent scene key (e.g. IMG_02_TILE_003 -> IMG_02)."""
    if "_TILE_" in sample_id:
        return sample_id.split("_TILE_")[0]
    return sample_id


def preprocess_cantarell_mask_array(raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Binary slick target + valid mask (all pixels valid; no 255 in corpus)."""
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    raw = raw.astype(np.uint8)
    uniq = set(np.unique(raw).tolist())
    if not uniq.issubset({0, 1, 2, 255}):
        raise ValueError(f"unexpected mask values {uniq}")
    target = (raw > 0).astype(np.float32)
    valid = (raw != 255).astype(np.float32)
    return target, valid


def extract_mask_tile(mask: np.ndarray, win: TileWindow) -> np.ndarray:
    patch = mask[win.y0 : win.y1, win.x0 : win.x1]
    if win.pad_bottom or win.pad_right:
        patch = np.pad(patch, ((0, win.pad_bottom), (0, win.pad_right)), mode="constant", constant_values=0)
    return patch


@dataclass(frozen=True)
class CantarellTileRecord:
    sample_id: str
    scene_group: str
    window: TileWindow
    tile_index: int


def build_train_tile_index(samples: List[CantarellSample]) -> List[CantarellTileRecord]:
    records: List[CantarellTileRecord] = []
    for s in samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        h, w = img.shape
        if h != EXPECTED_HEIGHT or w != EXPECTED_WIDTH:
            raise ValueError(f"{s.sample_id}: expected 600x800, got {h}x{w}")
        gid = scene_group_id(s.sample_id)
        for i, win in enumerate(iter_tile_windows(h, w, TILE_SIZE, OVERLAP)):
            records.append(CantarellTileRecord(s.sample_id, gid, win, i))
    return records


def compute_sampler_weights(
    records: List[CantarellTileRecord],
    samples_by_id: Dict[str, CantarellSample],
    *,
    fg_boost: float = 3.0,
    small_slick_extra: float = 1.0,
    small_slick_frac: float = 0.005,
) -> np.ndarray:
    weights = np.zeros(len(records), dtype=np.float64)
    by_scene: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        by_scene.setdefault(rec.scene_group, []).append(idx)

    cache_mask: Dict[str, np.ndarray] = {}

    def mask_for(sid: str) -> np.ndarray:
        if sid not in cache_mask:
            m = np.array(Image.open(samples_by_id[sid].mask_path))
            if m.ndim == 3:
                m = m[:, :, 0]
            cache_mask[sid] = m
        return cache_mask[sid]

    for _gid, idxs in by_scene.items():
        raw_ws: List[float] = []
        for idx in idxs:
            rec = records[idx]
            gt_tile = extract_mask_tile(mask_for(rec.sample_id), rec.window)
            has_fg = bool((gt_tile > 0).any())
            w = fg_boost if has_fg else 1.0
            if has_fg and float(gt_tile.mean()) < small_slick_frac:
                w *= small_slick_extra
            raw_ws.append(w)
        s = sum(raw_ws)
        for idx, w in zip(idxs, raw_ws):
            weights[idx] = w / max(s, 1e-9)
    weights /= weights.sum()
    return weights


def compute_sampler_weights_v31(
    records: List[CantarellTileRecord],
    samples_by_id: Dict[str, CantarellSample],
    thresholds: Dict[str, Any],
    *,
    fg_boost: float = 3.0,
    small_component_boost: float = 2.25,
    thin_component_boost: float = 1.75,
    max_tile_boost: float = 4.5,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Component-aware boosts; scene-normalised (train thresholds only)."""
    from ml.data.external.cantarell_slick_components import tile_component_flags

    weights = np.zeros(len(records), dtype=np.float64)
    meta_rows: List[Dict[str, Any]] = []
    by_scene: Dict[str, List[int]] = {}
    mask_cache: Dict[str, np.ndarray] = {}

    def mask_for(sid: str) -> np.ndarray:
        if sid not in mask_cache:
            m = np.array(Image.open(samples_by_id[sid].mask_path))
            if m.ndim == 3:
                m = m[:, :, 0]
            mask_cache[sid] = m
        return mask_cache[sid]

    for idx, rec in enumerate(records):
        by_scene.setdefault(rec.scene_group, []).append(idx)

    for idx, rec in enumerate(records):
        flags = tile_component_flags(mask_for(rec.sample_id), rec.window, thresholds)
        w = 1.0
        if flags["has_fg"]:
            w *= fg_boost
        if flags["n_small"] > 0:
            w *= small_component_boost
        if flags["n_thin"] > 0:
            w *= thin_component_boost
        w = min(w, max_tile_boost)
        meta_rows.append(
            {
                "tile_idx": idx,
                "sample_id": rec.sample_id,
                "scene_group": rec.scene_group,
                **flags,
                "raw_weight_pre_norm": w,
            }
        )

    for _gid, idxs in by_scene.items():
        raw = [meta_rows[i]["raw_weight_pre_norm"] for i in idxs]
        s = sum(raw)
        for i, w in zip(idxs, raw):
            weights[i] = w / max(s, 1e-9)
    weights /= weights.sum()
    return weights, meta_rows


def tile_sampling_bucket(meta: Dict[str, Any], *, large_fg_min: float = 0.02) -> str:
    if not meta.get("has_fg"):
        return "negative"
    if meta.get("n_thin", 0) > 0:
        return "thin"
    if meta.get("n_small", 0) > 0:
        return "small"
    if float(meta.get("fg_fraction", 0.0)) >= large_fg_min:
        return "large"
    return "other_positive"


def analyze_weighted_distribution(
    weights: np.ndarray,
    meta_rows: List[Dict[str, Any]],
    *,
    label: str,
    seed: int = 42,
    n_draws: Optional[int] = None,
    large_fg_min: float = 0.02,
) -> Dict[str, Any]:
    """Expected and simulated one-epoch draw statistics (WeightedRandomSampler-like)."""
    n = len(weights)
    n_draws = int(n_draws or n)
    w = weights.astype(np.float64)
    w /= w.sum()
    if meta_rows and meta_rows[0].get("sampling_category"):
        buckets = [str(m["sampling_category"]) for m in meta_rows]
    else:
        buckets = [tile_sampling_bucket(m, large_fg_min=large_fg_min) for m in meta_rows]
    bucket_mass: Dict[str, float] = {}
    expected_pos_fg_cov = 0.0
    for idx, wi in enumerate(w):
        b = buckets[idx]
        bucket_mass[b] = bucket_mass.get(b, 0.0) + float(wi)
        if meta_rows[idx].get("has_fg"):
            expected_pos_fg_cov += float(wi) * float(meta_rows[idx].get("fg_fraction", 0.0))

    rng = np.random.default_rng(seed)
    draws = rng.choice(n, size=n_draws, replace=True, p=w)
    draw_bucket = {b: 0 for b in bucket_mass}
    if not draw_bucket:
        draw_bucket = {"_all": 0}
    by_image: Dict[str, int] = {}
    by_tile: Dict[int, int] = {}
    comp_hits: Dict[str, int] = {}
    sim_pos_fg = 0.0
    for d in draws:
        m = meta_rows[d]
        b = buckets[d]
        draw_bucket[b] += 1
        by_image[m["sample_id"]] = by_image.get(m["sample_id"], 0) + 1
        by_tile[d] = by_tile.get(d, 0) + 1
        sim_pos_fg += float(m.get("fg_fraction", 0.0))
        for cid in m.get("component_ids") or []:
            key = f"{m['sample_id']}:{cid}"
            comp_hits[key] = comp_hits.get(key, 0) + 1
    tile_counts = np.array(list(by_tile.values()), dtype=np.int64)
    img_counts = np.array(list(by_image.values()), dtype=np.int64)
    neg_mass = float(bucket_mass.get("negative", 0.0) + bucket_mass.get("hard_negative", 0.0))
    if "natural" in bucket_mass:
        for idx, wi in enumerate(w):
            if buckets[idx] == "natural" and not meta_rows[idx].get("has_fg"):
                neg_mass += float(wi)
    return {
        "label": label,
        "n_tiles": n,
        "n_draws_simulated": n_draws,
        "seed": seed,
        "bucket_fraction_expected": {k: v for k, v in bucket_mass.items()},
        "bucket_fraction_simulated": {k: v / n_draws for k, v in draw_bucket.items()},
        "negative_tile_fraction_expected": neg_mass,
        "positive_pixel_coverage_expected": expected_pos_fg_cov,
        "positive_pixel_coverage_simulated": sim_pos_fg / n_draws,
        "per_image_draws_max": int(img_counts.max()) if img_counts.size else 0,
        "per_image_draws_mean": float(img_counts.mean()) if img_counts.size else 0.0,
        "per_image_draws_p95": float(np.percentile(img_counts, 95)) if img_counts.size else 0.0,
        "per_tile_repeats_max": int(tile_counts.max()) if tile_counts.size else 0,
        "per_tile_repeats_mean": float(tile_counts.mean()) if tile_counts.size else 0.0,
        "unique_components_touched": len(comp_hits),
        "component_repeat_max": int(max(comp_hits.values())) if comp_hits else 0,
        "top_images_by_draws": sorted(by_image.items(), key=lambda x: -x[1])[:15],
    }


V32_MIX_KEYS = ("natural", "small", "thin", "hard_negative")


def compute_sampler_weights_v32(
    records: List[CantarellTileRecord],
    samples_by_id: Dict[str, CantarellSample],
    thresholds: Dict[str, Any],
    *,
    mix_natural: float = 0.70,
    mix_small: float = 0.15,
    mix_thin: float = 0.10,
    mix_hard_neg: float = 0.05,
    hard_neg_top_frac: float = 0.25,
    max_tile_weight_mult: float = 3.0,
    max_image_weight_fraction: float = 0.045,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Mutually exclusive stratified mixer — no fg_boost stacking (Phase 0.20)."""
    from ml.data.external.cantarell_slick_components import tile_component_flags

    mix = {
        "natural": mix_natural,
        "small": mix_small,
        "thin": mix_thin,
        "hard_negative": mix_hard_neg,
    }
    total = sum(mix.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"v32 mix fractions must sum to 1, got {total}")

    meta_rows: List[Dict[str, Any]] = []
    neg_scores = np.zeros(len(records), dtype=np.float64)
    mask_cache: Dict[str, np.ndarray] = {}

    def mask_for(sid: str) -> np.ndarray:
        if sid not in mask_cache:
            m = np.array(Image.open(samples_by_id[sid].mask_path))
            if m.ndim == 3:
                m = m[:, :, 0]
            mask_cache[sid] = m
        return mask_cache[sid]

    for idx, rec in enumerate(records):
        flags = tile_component_flags(mask_for(rec.sample_id), rec.window, thresholds)
        if not flags["has_fg"]:
            img_u8, _ = load_sar_uint8_vv(samples_by_id[rec.sample_id].image_path)
            neg_scores[idx] = float(extract_tile_padded(img_u8, rec.window).std())
        meta_rows.append(
            {
                "tile_idx": idx,
                "sample_id": rec.sample_id,
                "scene_group": rec.scene_group,
                "window_y0": rec.window.y0,
                "window_x0": rec.window.x0,
                **flags,
            }
        )

    neg_idx = [i for i, m in enumerate(meta_rows) if not m["has_fg"]]
    hn_thresh = (
        float(np.percentile(neg_scores[neg_idx], 100 * (1.0 - hard_neg_top_frac))) if neg_idx else float("inf")
    )

    cat_counts: Dict[str, int] = {k: 0 for k in V32_MIX_KEYS}
    for idx, m in enumerate(meta_rows):
        if m["n_thin"] > 0:
            cat = "thin"
        elif m["n_small"] > 0:
            cat = "small"
        elif (not m["has_fg"]) and neg_scores[idx] >= hn_thresh:
            cat = "hard_negative"
        else:
            cat = "natural"
        m["sampling_category"] = cat
        m["tile_bucket"] = tile_sampling_bucket(m)
        cat_counts[cat] += 1

    weights = np.zeros(len(records), dtype=np.float64)
    for idx, m in enumerate(meta_rows):
        c = m["sampling_category"]
        weights[idx] = mix[c] / max(cat_counts[c], 1)

    uniform = 1.0 / len(records)
    weights = np.minimum(weights, max_tile_weight_mult * uniform)

    # Cap per-image total weight to preserve diversity.
    by_image: Dict[str, List[int]] = {}
    for idx, m in enumerate(meta_rows):
        by_image.setdefault(m["sample_id"], []).append(idx)
    cap = max_image_weight_fraction
    for _sid, idxs in by_image.items():
        s = float(weights[idxs].sum())
        if s > cap and s > 0:
            weights[idxs] *= cap / s

    # Re-align stratum mass after diversity caps.
    for c in V32_MIX_KEYS:
        idxs = [i for i, m in enumerate(meta_rows) if m["sampling_category"] == c]
        if not idxs:
            continue
        cur = float(weights[idxs].sum())
        if cur > 0:
            weights[idxs] *= mix[c] / cur
    weights /= weights.sum()
    for idx, w in enumerate(weights):
        meta_rows[idx]["weight"] = float(w)
    return weights, meta_rows


def compute_sampler_weights_v33(
    records: List[CantarellTileRecord],
    samples_by_id: Dict[str, CantarellSample],
    thresholds: Dict[str, Any],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Phase 0.22 proposal: 92/5/2/1 mild stratified mixer, no fg_boost."""
    return compute_sampler_weights_v32(
        records,
        samples_by_id,
        thresholds,
        mix_natural=0.92,
        mix_small=0.05,
        mix_thin=0.02,
        mix_hard_neg=0.01,
        max_tile_weight_mult=2.5,
        max_image_weight_fraction=0.035,
    )


def compare_sampler_distributions(
    w_baseline: np.ndarray,
    w_v31: np.ndarray,
    meta_v31: List[Dict[str, Any]],
) -> Dict[str, Any]:
    small_idxs = [m["tile_idx"] for m in meta_v31 if m.get("n_small", 0) > 0]
    thin_idxs = [m["tile_idx"] for m in meta_v31 if m.get("n_thin", 0) > 0]
    return {
        "mean_weight_baseline": float(w_baseline.mean()),
        "mean_weight_v31": float(w_v31.mean()),
        "mean_weight_small_tiles_baseline": float(w_baseline[small_idxs].mean()) if small_idxs else 0.0,
        "mean_weight_small_tiles_v31": float(w_v31[small_idxs].mean()) if small_idxs else 0.0,
        "mean_weight_thin_tiles_baseline": float(w_baseline[thin_idxs].mean()) if thin_idxs else 0.0,
        "mean_weight_thin_tiles_v31": float(w_v31[thin_idxs].mean()) if thin_idxs else 0.0,
        "uplift_small_tiles": float(
            (w_v31[small_idxs].mean() / max(w_baseline[small_idxs].mean(), 1e-12)) if small_idxs else 1.0
        ),
    }


class CantarellTileDataset(Dataset):
    def __init__(
        self,
        samples: List[CantarellSample],
        records: List[CantarellTileRecord],
        *,
        augment: bool = False,
        seed: int = 42,
    ):
        self.samples_by_id = {s.sample_id: s for s in samples}
        self.records = records
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _maybe_augment(
        self, image: np.ndarray, target: np.ndarray, valid: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.augment:
            return image, target, valid
        k = int(self.rng.integers(0, 4))
        if k:
            image = np.rot90(image, k)
            target = np.rot90(target, k)
            valid = np.rot90(valid, k)
        if self.rng.random() < 0.5:
            image = np.flip(image, axis=1).copy()
            target = np.flip(target, axis=1).copy()
            valid = np.flip(valid, axis=1).copy()
        if self.rng.random() < 0.5:
            image = np.flip(image, axis=0).copy()
            target = np.flip(target, axis=0).copy()
            valid = np.flip(valid, axis=0).copy()
        return np.ascontiguousarray(image), np.ascontiguousarray(target), np.ascontiguousarray(valid)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        s = self.samples_by_id[rec.sample_id]
        img_u8, _ = load_sar_uint8_vv(s.image_path)
        raw_m = np.array(Image.open(s.mask_path))
        tile_u8 = extract_tile_padded(img_u8, rec.window)
        tile_m = extract_mask_tile(raw_m, rec.window)
        gray, _ = preprocess_image_array(tile_u8)
        target, valid = preprocess_cantarell_mask_array(tile_m)
        gray, target, valid = self._maybe_augment(gray, target, valid)
        x = torch.from_numpy(gray).unsqueeze(0).float()
        y = torch.from_numpy(target).unsqueeze(0).float()
        v = torch.from_numpy(valid).unsqueeze(0).float()
        return {
            "image": x,
            "mask": y,
            "valid": v,
            "valid_fraction": float(valid.mean()),
            "sample_id": rec.sample_id,
            "scene_group": rec.scene_group,
            "tile_index": rec.tile_index,
            "dataset_tile_idx": idx,
            "y0": rec.window.y0,
            "x0": rec.window.x0,
        }


def verify_cantarell_dataset(root: Optional[Path] = None) -> Dict[str, Any]:
    """Integrity checks for official splits (no test leakage)."""
    root = root or default_dataset_root()
    report: Dict[str, Any] = {
        "root": str(root),
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "mask_policy": MASK_POLICY_CANTARELL,
        "splits": {},
        "ok": True,
        "errors": [],
    }
    seen_ids: set[str] = set()
    for split in ("train", "val", "test"):
        samples = load_split(root, split)
        rows: List[Dict[str, Any]] = []
        for s in samples:
            if s.sample_id in seen_ids:
                report["errors"].append(f"duplicate sample_id {s.sample_id}")
                report["ok"] = False
            seen_ids.add(s.sample_id)
            img_u8, meta = load_sar_uint8_vv(s.image_path)
            gt = load_mask_binary(s.mask_path)
            if img_u8.shape != gt.shape:
                report["errors"].append(f"{s.sample_id}: image/mask shape mismatch")
                report["ok"] = False
            rows.append(
                {
                    "sample_id": s.sample_id,
                    "scene_group": scene_group_id(s.sample_id),
                    "shape": list(img_u8.shape),
                    "rgb_channel_diff": meta.get("rgb_max_channel_diff", 0.0),
                }
            )
        report["splits"][split] = {"count": len(samples), "samples": rows}
    expected = {"train": 108, "val": 43, "test": 22}
    for k, n in expected.items():
        if report["splits"][k]["count"] != n:
            report["errors"].append(f"split {k}: expected {n}, got {report['splits'][k]['count']}")
            report["ok"] = False
    return report


def write_training_manifest(exp_dir: Path, root: Path) -> Path:
    manifest = {
        "dataset": "cantarell_2020",
        "root": str(root),
        "mask_policy": MASK_POLICY_CANTARELL,
        "tile": TILE_SIZE,
        "overlap": OVERLAP,
        "train_scenes_only_for_tiles": True,
        "splits": {
            sp: [scene_group_id(s.sample_id) for s in load_split(root, sp)]
            for sp in ("train", "val", "test")
        },
    }
    path = exp_dir / "training_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
