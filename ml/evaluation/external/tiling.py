"""Overlapped 256x256 tiling and stitching for external 800x600 scenes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np


@dataclass(frozen=True)
class TileWindow:
    y0: int
    x0: int
    y1: int
    x1: int
    pad_top: int
    pad_left: int
    pad_bottom: int
    pad_right: int


def iter_tile_windows(
    height: int,
    width: int,
    tile: int = 256,
    overlap: int = 64,
) -> Iterator[TileWindow]:
    if overlap >= tile:
        raise ValueError("overlap must be < tile")
    stride = tile - overlap
    ys: List[int] = []
    y = 0
    while True:
        ys.append(y)
        if y + tile >= height:
            break
        y += stride
        if y + tile > height:
            y = height - tile
    xs: List[int] = []
    x = 0
    while True:
        xs.append(x)
        if x + tile >= width:
            break
        x += stride
        if x + tile > width:
            x = width - tile
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            y1 = min(y0 + tile, height)
            x1 = min(x0 + tile, width)
            yield TileWindow(
                y0=y0,
                x0=x0,
                y1=y1,
                x1=x1,
                pad_top=0,
                pad_left=0,
                pad_bottom=max(0, tile - (y1 - y0)),
                pad_right=max(0, tile - (x1 - x0)),
            )


def extract_tile_padded(image: np.ndarray, win: TileWindow) -> np.ndarray:
    """Extract uint8 HxW tile; constant-pad with edge values to 256x256."""
    patch = image[win.y0 : win.y1, win.x0 : win.x1]
    if win.pad_bottom or win.pad_right:
        out = np.pad(
            patch,
            ((0, win.pad_bottom), (0, win.pad_right)),
            mode="edge",
        )
    else:
        out = patch
    if out.shape != (256, 256):
        raise ValueError(f"tile shape {out.shape} expected 256x256")
    return out.astype(np.uint8)


def stitch_probability_tiles(
    height: int,
    width: int,
    tile_probs: List[Tuple[TileWindow, np.ndarray]],
) -> np.ndarray:
    """Average overlapping tile predictions (equal weight per cover count)."""
    acc = np.zeros((height, width), dtype=np.float32)
    cnt = np.zeros((height, width), dtype=np.float32)
    for win, prob in tile_probs:
        ph, pw = win.y1 - win.y0, win.x1 - win.x0
        acc[win.y0 : win.y1, win.x0 : win.x1] += prob[:ph, :pw]
        cnt[win.y0 : win.y1, win.x0 : win.x1] += 1.0
    cnt = np.maximum(cnt, 1.0)
    return acc / cnt
