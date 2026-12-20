"""
PyTorch Dataset + data-loading helpers for the REAL S1 pilot corpus.

Tiles each 2048x2048x2 (VV, VH) Sigma0-dB image product into fixed 256x256
patches and pairs them with their ground-truth masks. Split/grouping integrity
comes from the manifest (parent_scene_id == image product), so a tile never
crosses a scene group. The dataset reads only rows that were actually
downloaded and verified (never fabricated paths).

Normalization clips raw Sigma0-dB values to [-50, 10] (np.clip(tile_img,
-50.0, 10.0) in _to_tensors) and leaves dynamic range otherwise unchanged.
It is a per-tile deterministic clamp -- no percentile scaling, no train-split
statistics, so nothing leaks across splits (documented in the experiment
config; see ml/data/real/dataset.py:_to_tensors).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .manifest_build import ManifestRow, load_manifest_rows
from . import storage

DEFAULT_TILE = 256

CACHE_DIR_REL = Path("processed/sentinel1/cache")
INDEX_REL = Path("processed/sentinel1/cache_index.csv")


def default_cache_dir() -> Path:
    return storage.data_root() / CACHE_DIR_REL


def stable_tile_meta(rows: List[Dict[str, Any]], split_json: Path) -> Dict[str, str]:
    """sample_id -> UPPERCASE dataset_split (TRAIN/VAL/TEST/LOCKED_TEST)."""
    assign: Dict[str, str] = {}
    if split_json.exists():
        data = json.loads(split_json.read_text(encoding="utf-8"))
        for split_name, sample_ids in data["splits"].items():
            for sid in sample_ids:
                assign[sid] = split_name.upper()
    return assign


def downloaded_rows(csv_path: Path) -> List[ManifestRow]:
    """Rows that were actually downloaded and verified (image + mask on disk)."""
    _int_fields = {"member_index", "image_size_bytes", "width", "height",
                   "channels", "positive_pixels"}
    rows = []
    for d in load_manifest_rows(csv_path):
        if d.get("downloaded") != "True" or not d.get("mask_rel_path"):
            continue
        kwargs = dict(d)
        kwargs["klass"] = d.get("class")
        kwargs.pop("class", None)
        for k in _int_fields:
            v = d.get(k)
            kwargs[k] = int(v) if v not in (None, "") else None
        rows.append(ManifestRow(**kwargs))
    return rows


def _read_cache_index(cache_dir: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """sample_id -> verified cache-index row dict (only for existing npz)."""
    cache_dir = Path(cache_dir) if cache_dir else None
    if cache_dir is None:
        cache_dir = default_cache_dir()
    index_path = cache_dir.parent / INDEX_REL.name
    if not index_path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with open(index_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("status") != "verified":
                continue
            sid = row.get("sample_id")
            if not sid:
                continue
            if (cache_dir / (sid + ".npz")).exists():
                out[sid] = row
    return out


def available_rows(
    csv_path: Path,
    cache_dir: Optional[Path] = None,
    include_locked_test: bool = False,
    splits: Optional[List[str]] = None,
    strict: bool = False,
    split_json: Optional[Path] = None,
) -> List[ManifestRow]:
    """Rows available for open-set loading: verified raw TIFF pairs and/or compact NPZ.

    Cached-only rows carry ``image_abs_path``/``mask_rel_path`` pointing at the
    compact npz (provenance from cache index; manifest ``downloaded`` is unchanged).

    ``LOCKED_TEST`` is never returned unless ``include_locked_test=True`` (holdout
    tooling only). Default research training must use TRAIN+VAL via split filters
    in the trainer, not via trusting the caller to omit TEST.
    """
    from .open_set_inventory import InventoryError, resolve_open_set_rows

    if cache_dir is None:
        cache_dir = default_cache_dir()
    if split_json is None:
        split_json = csv_path.resolve().parents[1] / "splits" / "real_s1_v1_split.json"
        if "REAL_S1_V2" in csv_path.name:
            alt = csv_path.resolve().parents[1] / "splits" / "real_s1_v2_split.json"
            if alt.is_file():
                split_json = alt
        if not split_json.exists():
            split_json = Path(__file__).resolve().parents[3] / "data/splits/real_s1_v1_split.json"
    try:
        res = resolve_open_set_rows(
            csv_path,
            split_json,
            cache_dir,
            include_locked_test=include_locked_test,
            splits=splits,
        )
    except InventoryError:
        raise
    if strict and res.duplicate_index_ids:
        raise InventoryError(
            "duplicate cache_index sample_id(s): %s" % res.duplicate_index_ids[:10]
        )
    if strict and not include_locked_test and res.locked_in_index:
        raise InventoryError(
            "LOCKED_TEST in cache index (%d rows); quarantine before training"
            % len(res.locked_in_index)
        )
    return res.rows


def tile_coords(h: int, w: int, tile: int = DEFAULT_TILE) -> List[Tuple[int, int, int, int]]:
    """Non-overlapping raster order (y1, y2, x1, x2); drops ragged right/bottom edge."""
    coords = []
    for y in range(0, h - tile + 1, tile):
        for x in range(0, w - tile + 1, tile):
            coords.append((y, y + tile, x, x + tile))
    return coords


def normalize_raster(img: np.ndarray) -> np.ndarray:
    """Shared train/eval preprocessing: clip raw Sigma0-dB to [-50, 10].

    Single source of truth for the normalization contract so training
    (RealS1Dataset._to_tensors) and evaluation (real_s1_train.py evaluate_split /
    _raster_loss) apply IDENTICAL clipping/scaling before the U-Net sees data.
    """
    return np.clip(img, -50.0, 10.0)


def load_npz_member(npz_path, member: str, dtype=None) -> np.ndarray:
    """Read one named member (``img.npy``/``mask.npy``) of a compact cache npz.

    Reads the compressed member fully into memory first (``ZipFile.read``) and
    only then parses it with ``numpy.lib.format.read_array`` over a BytesIO.
    This deliberately avoids ``np.load(NpzFile.__getitem__)`` streaming path
    (``ZipExtFile -> format._read_bytes``), which repeatedly native-crashed /
    hung on this host after many in-process compressed-member reads (measured
    AVs at different rows each full scan, while every file itself decodes
    cleanly -> a reader-level fault, not corrupt content).
    """
    import io
    from zipfile import ZipFile

    from numpy.lib import format as npy_format

    with ZipFile(str(npz_path), mode="r") as zf:
        raw = zf.read(member)
    arr = npy_format.read_array(io.BytesIO(raw), allow_pickle=False,
                                max_header_size=10000000)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


class RealS1Dataset(Dataset):
    """Reads real (VV, VH) TIFF + uint8 mask pairs, tiles them, returns tensors.

    Decoded image/mask pairs are cached on the instance (bounded by
    ``cache_max`` items) so repeated per-crop reads do not re-decode the full
    2048x2048x2 TIFF (a major CPU training bottleneck).

    ``positive_fraction`` enables positive-aware crop sampling: with that
    probability a crop window is drawn from precomputed windows that contain
    at least one ground-truth positive pixel; otherwise sampling is uniform.
    The remaining (1 - ``positive_fraction``) draws keep background/empty
    crops in the stream. This does not fabricate any pixel content.
    """

    def __init__(
        self,
        rows: List[ManifestRow],
        splits: List[str],
        tile: int = DEFAULT_TILE,
        split_map: Optional[Dict[str, str]] = None,
        augment: bool = False,
        crops_per_image: int = 1,
        seed: int = 42,
        positive_fraction: float = 0.0,
        cache_max: int = 64,
        cache_dir: Optional[Path] = None,
        hard_negative_fraction: float = 0.0,
        hard_negative_origins: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        brightness_db: float = 0.0,
        worker_seed_fix: bool = False,
        sampling_tables: Optional[dict] = None,
        scene_norm: str = "",
        scene_norm_ref: Optional[Tuple[float, float]] = None,
        scene_norm_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.brightness_db = float(brightness_db)
        self.sampling_tables = sampling_tables
        self.scene_norm = scene_norm or ""
        self.scene_norm_ref = scene_norm_ref
        self.scene_norm_cache = scene_norm_cache
        self.scene_norm_audit: Dict[str, Dict[str, float]] = {}
        if self.scene_norm not in ("", "median"):
            raise ValueError("scene_norm must be empty or 'median'")
        if self.scene_norm == "median" and (
            scene_norm_ref is None or len(scene_norm_ref) != 2
        ):
            raise ValueError("scene_norm median requires scene_norm_ref")
        if sampling_tables is not None and set(splits) != {"TRAIN"}:
            raise ValueError("weighted sampling is TRAIN-only")
        if not np.isfinite(self.brightness_db) or not 0 <= self.brightness_db <= 3:
            raise ValueError("brightness_db must be finite and between 0 and 3")
        if self.brightness_db and (not augment or set(splits) != {"TRAIN"}):
            raise ValueError("brightness augmentation is TRAIN-only and requires augment=True")
        # Separate stream preserves the original crop/geometric augmentation sequence.
        self.brightness_rng = np.random.RandomState(seed + 104729)
        self.tile = tile
        self.augment = augment
        self.crops_per_image = max(1, crops_per_image)
        self.positive_fraction = float(positive_fraction)
        # A2 (additive): for images listed in ``hard_negative_origins`` (TRAIN
        # look-alikes, see ml/data/real/hard_negatives.py), draw the crop from
        # one of their dark windows with this probability, else uniformly.
        # With fraction 0 (default) no extra RNG call is made, so crops are
        # identical to the original sampler.
        self.hard_negative_fraction = float(hard_negative_fraction)
        self.hard_negative_origins = dict(hard_negative_origins or {})
        self.rng = np.random.RandomState(seed)
        self.worker_seed_fix = bool(worker_seed_fix)
        self._epoch = 0
        self._base_seed = int(seed)
        self._worker_crop_rng: Optional[np.random.RandomState] = None
        self.split_map = split_map or {}
        self.cache_max = cache_max
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._collect_cache = False
        self.items: List[Dict[str, Any]] = []
        for r in rows:
            sp = self.split_map.get(r.sample_id)
            if sp not in splits:
                continue
            npz = None
            if self.cache_dir is not None:
                cand = self.cache_dir / (r.sample_id + ".npz")
                if cand.exists():
                    npz = cand
            if npz is None and str(r.image_abs_path or "").endswith(".npz"):
                npz = Path(r.image_abs_path)
            if npz is not None:
                self.items.append({
                    "sample_id": r.sample_id, "klass": r.klass, "split": sp,
                    "img": npz, "mask": npz, "cached": True, "pos_origins": [],
                })
                continue
            img_path = Path(r.image_abs_path)
            mask_path = storage.abspath(r.mask_rel_path)
            if not img_path.exists() or not mask_path.exists():
                continue
            self.items.append({
                "sample_id": r.sample_id, "klass": r.klass, "split": sp,
                "img": img_path, "mask": mask_path, "cached": False,
                "pos_origins": [],
            })
        # Always use bounded LRU caching (large TRAIN splits must not reload
        # every 2048² npz on each crop — that amplifies zip/native reader stress).
        self._collect_cache = True
        skip_pre = os.environ.get("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "").lower() in (
            "1", "true", "yes")
        # Full upfront mask scans over 1k+ scenes reliably hang/native-crash on
        # this host; positive windows are computed lazily per item on first use.
        if self.positive_fraction > 0.0 and not skip_pre and len(self.items) <= 256:
            self._precompute_positive_origins()

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._refresh_worker_crop_rng()

    def _refresh_worker_crop_rng(self) -> None:
        """One RandomState per worker per epoch (reused across crops in that epoch)."""
        if not self.worker_seed_fix:
            self._worker_crop_rng = None
            return
        import torch.utils.data as tud
        wi = tud.get_worker_info()
        wid = wi.id if wi is not None else 0
        self._worker_crop_rng = np.random.RandomState(
            self._base_seed + wid * 1_000_003 + self._epoch * 10_007)

    def _crop_rng(self) -> np.random.RandomState:
        if not self.worker_seed_fix:
            return self.rng
        if self._worker_crop_rng is None:
            self._refresh_worker_crop_rng()
        return self._worker_crop_rng

    def __len__(self) -> int:
        return len(self.items) * self.crops_per_image

    def _precompute_positive_origins(self) -> None:
        """Locate crop windows containing >=1 positive pixel (mask-only decode)."""
        import os
        import time as _time
        _trace = os.environ.get("MARINEX_TRACE_PRECOMPUTE") == "1"
        _n_items = len(self.items)
        for _idx, item in enumerate(self.items):
            if self.positive_fraction > 0.0:
                try:
                    _t0 = _time.time()
                    if item.get("cached"):
                        mask = load_npz_member(item["mask"], "mask.npy",
                                               dtype=np.uint8)
                    else:
                        import tifffile
                        with tifffile.TiffFile(str(item["mask"]), mode="r") as tf:
                            mask = np.asarray(tf.asarray(), dtype=np.uint8)
                    item["pos_origins"] = self._positive_origins(mask)
                    item["pos_scanned"] = True
                    if _trace:
                        print("[precompute] idx=%d/%d sample=%s cache=%s "
                              "dt=%.3fs"
                              % (_idx + 1, _n_items, item["sample_id"],
                                 item["mask"] if item.get("cached")
                                 else "tiff",
                                 _time.time() - _t0), flush=True)
                except Exception:  # noqa: BLE001
                    item["pos_origins"] = []

    @staticmethod
    def _positive_origins(mask: np.ndarray, tile: int = DEFAULT_TILE,
                          step: int = 128) -> List[Tuple[int, int]]:
        """Vertices (y, x) of tile-sized windows that contain >=1 positive pixel."""
        h, w = mask.shape
        origins: List[Tuple[int, int]] = []
        for y in range(0, max(1, h - tile + 1), step):
            for x in range(0, max(1, w - tile + 1), step):
                y2, x2 = min(y + tile, h), min(x + tile, w)
                if mask[y:y2, x:x2].any():
                    origins.append((y, x))
        return origins

    def _load(self, item: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        if item.get("cached"):
            img = load_npz_member(item["img"], "img.npy", dtype=np.float32)
            mask = load_npz_member(item["img"], "mask.npy", dtype=np.uint8)
            return img, mask
        import tifffile
        with tifffile.TiffFile(str(item["img"]), mode="r") as tf:
            img = np.asarray(tf.asarray(), dtype=np.float32)
        if img.ndim == 3 and img.shape[0] in (1, 2) and img.shape[1] > img.shape[2]:
            img = img.transpose(1, 2, 0)
        with tifffile.TiffFile(str(item["mask"]), mode="r") as tf:
            mask = np.asarray(tf.asarray(), dtype=np.uint8)
        return img, mask

    def _ensure_positive_origins(self, item: Dict[str, Any], mask: np.ndarray) -> None:
        """Lazy positive-window scan, at most once per item.

        Uses the mask already decoded by ``_get_pair`` (no extra npz/TIFF read)
        and marks the item scanned even when it has no positives -- no_oil /
        lookalike masks are all zeros by design, and re-scanning them on every
        crop would re-decode the full 2048x2048 mask each time.
        """
        if self.positive_fraction <= 0.0 or item.get("pos_scanned"):
            return
        item["pos_origins"] = self._positive_origins(mask)
        item["pos_scanned"] = True

    def _get_pair(self, item: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        sid = item["sample_id"]
        pair = self._cache.pop(sid, None)
        if pair is None:
            pair = self._load(item)
            if not self._collect_cache:
                return pair
            while len(self._cache) >= max(1, self.cache_max):
                del self._cache[next(iter(self._cache))]  # evict least recent
        self._cache[sid] = pair  # (re)insert as most recently used
        return pair

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        item = self.items[index % len(self.items)]
        img, mask = self._get_pair(item)
        scene_meta = None
        scene_cached_medians = None
        if self.scene_norm == "median":
            from .scene_norm import normalize_crop, normalize_scene
            sid = item["sample_id"]
            if self.scene_norm_cache is not None and sid in self.scene_norm_cache:
                entry = self.scene_norm_cache[sid]
                medians = (float(entry["scene_median_ch0"]), float(entry["scene_median_ch1"]))
                inv_frac = float(entry["invalid_fraction"])
                scene_cached_medians = medians
            else:
                img, medians, inv_frac = normalize_scene(img, self.scene_norm_ref)
            scene_meta = {
                "scene_median_ch0": medians[0],
                "scene_median_ch1": medians[1],
                "invalid_fraction": inv_frac,
            }
            self.scene_norm_audit[sid] = scene_meta
        if self.sampling_tables is None:
            self._ensure_positive_origins(item, mask)
        h, w = img.shape[:2]
        y, x = 0, 0
        draw = "full_image"
        blob_crop = False
        if self.sampling_tables is not None:
            from .retrain_sampling import choose_crop
            sc = self.sampling_tables["scenes"][item["sample_id"]]
            picked, draw = choose_crop(
                self._crop_rng(), positive=sc["positive"], hard_negative=sc["hard_negative"],
                uniform=sc["uniform"], positive_fraction=self.positive_fraction,
                hard_negative_fraction=self.hard_negative_fraction, height=h, width=w,
                tile=self.tile, hardneg_weight=self.sampling_tables["hardneg_weight"], weighted=True)
            y, x = picked[:2]
            blob_crop = bool(picked[3])
            if int((mask[y:y+self.tile, x:x+self.tile] > 0).sum()) != picked[2]:
                raise ValueError("measured crop table disagrees with TRAIN mask")
        elif h > self.tile or w > self.tile:
            hn = (self.hard_negative_origins.get(item["sample_id"])
                  if self.hard_negative_fraction > 0.0 else None)
            crng = self._crop_rng()
            if (self.positive_fraction > 0.0 and item["pos_origins"]
                    and crng.rand() < self.positive_fraction):
                y, x = item["pos_origins"][int(crng.randint(len(item["pos_origins"])))]
                draw = "positive_window"
            elif hn and crng.rand() < self.hard_negative_fraction:
                y, x = hn[int(crng.randint(len(hn)))]
                y = min(max(0, int(y)), max(0, h - self.tile))
                x = min(max(0, int(x)), max(0, w - self.tile))
                draw = "hard_negative"
            else:
                y = int(crng.randint(0, max(1, h - self.tile + 1)))
                x = int(crng.randint(0, max(1, w - self.tile + 1)))
                draw = "uniform"
        tile_img = img[y:y + self.tile, x:x + self.tile]
        tile_mask = mask[y:y + self.tile, x:x + self.tile]
        if scene_cached_medians is not None:
            from .scene_norm import normalize_crop
            tile_img = normalize_crop(tile_img, scene_cached_medians, self.scene_norm_ref)
        if self.augment:
            tile_img, tile_mask = self._augment(tile_img, tile_mask)
        img_t, mask_t, meta = self._to_tensors(tile_img, tile_mask, item)
        meta["draw"] = draw
        if self.sampling_tables is not None:
            meta["zero_overlap_blob_crop"] = blob_crop
        if scene_meta is not None:
            meta.update(scene_meta)
        return img_t, mask_t, meta

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.rand() < 0.5:
            img, mask = np.fliplr(img), np.fliplr(mask)
        if self.rng.rand() < 0.5:
            img, mask = np.flipud(img), np.flipud(mask)
        k = int(self.rng.randint(0, 4))
        if k:
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        if self.brightness_db:
            # Same offset in both channels preserves their difference. New array:
            # never modify the cached raster or target. Clipping occurs in _to_tensors.
            img = img + np.float32(self.brightness_rng.uniform(-self.brightness_db, self.brightness_db))
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def _to_tensors(self, tile_img: np.ndarray, tile_mask: np.ndarray,
                    item: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if tile_img.ndim == 2:
            tile_img = tile_img[..., None]
        tile_img = normalize_raster(tile_img)
        img_t = torch.from_numpy(tile_img).permute(2, 0, 1).float().contiguous()
        mask_t = torch.from_numpy(tile_mask).float().unsqueeze(0)
        meta = {
            "sample_id": item["sample_id"], "klass": item["klass"],
            "split": item["split"], "tile_hw": (self.tile, self.tile),
        }
        return img_t, mask_t, meta


def build_real_loaders(
    csv_path: Path,
    split_json: Path,
    splits: List[str],
    tile: int = DEFAULT_TILE,
    augment: bool = False,
    batch_size: int = 8,
    num_workers: int = 2,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
) -> Dict[str, DataLoader]:
    rows = available_rows(csv_path, cache_dir)
    split_map = stable_tile_meta(rows, split_json)
    ds = RealS1Dataset(rows, splits, tile=tile, split_map=split_map,
                       augment=augment, seed=seed, cache_dir=cache_dir)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=(augment and "TRAIN" in splits),
        num_workers=num_workers, pin_memory=False,
    )
    return {",".join(splits): loader}


def sar_collate_fn(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    masks = torch.stack([b[1] for b in batch], dim=0)
    meta = [b[2] for b in batch]
    return images, masks, meta


class SceneGroupedSampler(torch.utils.data.Sampler[int]):
    """Opt-in block-shuffle sampler: take K scenes, pool & shuffle their crops.

    With ``block_size=8`` (default) and ``RealS1Dataset.cache_max=64``, all K
    scenes stay resident in the LRU cache while their pooled crops are shuffled
    and batched, so each 2048x2048 NPZ loads once per epoch while mixing scenes
    within each batch.
    """

    def __init__(self, dataset: RealS1Dataset, seed: int = 42, block_size: int = 8):
        self.dataset = dataset
        self.seed = int(seed)
        self.block_size = max(1, int(block_size))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        n_items = len(self.dataset.items)
        crops = self.dataset.crops_per_image
        rng = np.random.RandomState(self.seed + self.epoch * 10_007)
        order = rng.permutation(n_items)
        for start in range(0, n_items, self.block_size):
            block = order[start:start + self.block_size]
            pool = [int(i) + c * n_items for i in block for c in range(crops)]
            rng.shuffle(pool)
            for idx in pool:
                yield idx
