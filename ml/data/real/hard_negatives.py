"""A2: dark, oil-like windows in TRAIN look-alike images (image-only, no model).

Look-alike masks are all zeros by design, so "where the look-alike is" must
come from the image. Oil and its look-alikes both damp capillary waves and
appear as regions darker than the surrounding sea in Sigma0 (dB). The
detector marks 8x8-pixel blocks of channel ``channel`` whose mean is at least
``contrast_db`` below the local background (masked box mean over
``background_blocks``; no-data 0 dB blocks excluded), and a 256x256 window
(same 128-px grid as the positive-window sampler) is a "dark window" when at
least ``min_dark_fraction`` of its blocks are dark.

Parameters were chosen on a TRAIN-only sample (36 oil / 24 no_oil / 24
look-alike images); scripts/build_real_s1_hard_negative_index.py reports the
full-TRAIN statistics. No VAL data was used.

The index is built from TRAIN rows only, records the split / manifest sha256
it was built against, and ``validate_index`` refuses it if any sample is not a
TRAIN look-alike of the current split. Nothing here reads VAL/TEST/LOCKED_TEST.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

DETECTOR_VERSION = "dark_v1"
DEFAULT_PARAMS = {
    "version": DETECTOR_VERSION,
    # Channel 1 carries the oil contrast in this collection: measured on TRAIN
    # oil images, channel-1 median inside oil is 4-9 dB below the sea, channel 0
    # only ~1 dB. (Its sea level, about -18 to -21 dB, looks like co-pol VV
    # although the config calls the stack "VV_VH"; ordering NOT verified
    # against source metadata.)
    "channel": 1,
    "block": 8,                # px per block side
    "background_blocks": 63,   # box size (blocks) for the local background mean (~504 px)
    "contrast_db": 3.0,        # dark if background - block >= this (dB)
    "valid_floor_db": -49.5,   # blocks at/below the clip floor are invalid (no-data)
    "window": 256,
    "step": 128,               # identical grid to RealS1Dataset._positive_origins
    "min_dark_fraction": 0.05, # >= 5 % of a window's blocks dark
}


def dark_block_map(img: np.ndarray, params: Mapping = DEFAULT_PARAMS) -> Tuple[np.ndarray, np.ndarray]:
    """(dark: bool[hb, wb], contrast_db: float32[hb, wb]) for one (H, W, C) image."""
    from scipy import ndimage

    b = int(params["block"])
    vv = np.asarray(img[..., int(params["channel"])] if img.ndim == 3 else img, dtype=np.float32)
    vv = np.clip(vv, -50.0, 10.0)
    hb, wb = vv.shape[0] // b, vv.shape[1] // b
    blocks = vv[: hb * b, : wb * b].reshape(hb, b, wb, b)
    finite = np.isfinite(blocks).all(axis=(1, 3))
    # exact 0 dB pixels are no-data fill in this collection (measured on TRAIN)
    nodata = (blocks == 0.0).any(axis=(1, 3))
    mean = np.where(finite, np.nan_to_num(blocks).mean(axis=(1, 3)), np.nan)
    valid = finite & ~nodata & (mean > float(params["valid_floor_db"]))
    size = int(params["background_blocks"])
    num = ndimage.uniform_filter(np.where(valid, mean, 0.0).astype(np.float64), size=size, mode="reflect")
    den = ndimage.uniform_filter(valid.astype(np.float64), size=size, mode="reflect")
    bg = num / np.maximum(den, 1e-9)
    contrast = np.where(valid, bg - np.where(valid, mean, 0.0), 0.0).astype(np.float32)
    dark = valid & (den > 0.25) & (contrast >= float(params["contrast_db"]))
    return dark, contrast


def window_dark_fractions(dark: np.ndarray, h: int, w: int,
                          params: Mapping = DEFAULT_PARAMS) -> List[Tuple[int, int, float]]:
    """(y, x, dark_fraction) for every window on the sampler grid."""
    b, win, step = int(params["block"]), int(params["window"]), int(params["step"])
    ii = np.pad(dark.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    nb = (win // b) ** 2
    out = []
    for y in range(0, max(1, h - win + 1), step):
        for x in range(0, max(1, w - win + 1), step):
            y0, x0 = y // b, x // b
            y1, x1 = min(y0 + win // b, dark.shape[0]), min(x0 + win // b, dark.shape[1])
            s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
            out.append((y, x, float(s) / nb))
    return out


def dark_windows(img: np.ndarray, params: Mapping = DEFAULT_PARAMS) -> List[Tuple[int, int]]:
    dark, _ = dark_block_map(img, params)
    thr = float(params["min_dark_fraction"])
    return [(y, x) for (y, x, f) in window_dark_fractions(dark, img.shape[0], img.shape[1], params)
            if f >= thr]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index(path: Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_index(index: Mapping, split_map: Mapping[str, str], klass_by_id: Mapping[str, str],
                   split_sha256: str, size_by_id: Optional[Mapping[str, Tuple[int, int]]] = None,
                   tile: int = 256) -> Dict[str, List[Tuple[int, int]]]:
    """Return {sample_id: [(y, x), ...]} or raise ValueError (hard integrity error)."""
    if index.get("detector", {}).get("version") != DETECTOR_VERSION:
        raise ValueError("hard-negative index detector version %r != %r"
                         % (index.get("detector", {}).get("version"), DETECTOR_VERSION))
    if index.get("split_sha256") != split_sha256:
        raise ValueError("hard-negative index was built against split %s, current split is %s"
                         % (index.get("split_sha256"), split_sha256))
    if index.get("built_from_split") != "TRAIN":
        raise ValueError("hard-negative index must be built from TRAIN only")
    out: Dict[str, List[Tuple[int, int]]] = {}
    for sid, wins in index["windows"].items():
        if split_map.get(sid) != "TRAIN":
            raise ValueError("hard-negative index contains non-TRAIN sample %s (%s)"
                             % (sid, split_map.get(sid)))
        if klass_by_id.get(sid) != "lookalike":
            raise ValueError("hard-negative index contains non-lookalike sample %s (%s)"
                             % (sid, klass_by_id.get(sid)))
        pts = [(int(y), int(x)) for y, x in wins]
        if size_by_id is not None and sid in size_by_id:
            h, w = size_by_id[sid]
            bad = [(y, x) for y, x in pts if y < 0 or x < 0 or y + tile > h or x + tile > w]
            if bad:
                raise ValueError("window outside image for %s: %s" % (sid, bad[:3]))
        if pts:
            out[sid] = pts
    return out
