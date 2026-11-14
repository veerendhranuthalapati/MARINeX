"""Cantarell fine-tune data / tiling invariants."""

from __future__ import annotations

import numpy as np

from ml.data.external.cantarell_tiles import (
    build_train_tile_index,
    extract_mask_tile,
    preprocess_cantarell_mask_array,
    scene_group_id,
    verify_cantarell_dataset,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_split
from ml.evaluation.external.tiling import extract_tile_padded, iter_tile_windows, stitch_probability_tiles


def test_mask_semantics_gt0():
    raw = np.array([[0, 1], [2, 0]], dtype=np.uint8)
    tgt, valid = preprocess_cantarell_mask_array(raw)
    assert tgt.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert valid.mean() == 1.0


def test_tile_image_mask_alignment():
    root = default_dataset_root()
    if not root.is_dir():
        return
    audit = verify_cantarell_dataset(root)
    assert audit["ok"]
    s = load_split(root, "train")[0]
    from PIL import Image
    from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv

    img, _ = load_sar_uint8_vv(s.image_path)
    m = np.array(Image.open(s.mask_path))
    win = next(iter(iter_tile_windows(img.shape[0], img.shape[1], 256, 64)))
    ti = extract_tile_padded(img, win)
    tm = extract_mask_tile(m, win)
    assert ti.shape == (256, 256)
    assert tm.shape == (256, 256)


def test_scene_group_id():
    assert scene_group_id("IMG_02_TILE_007") == "IMG_02"


def test_train_tile_count():
    root = default_dataset_root()
    if not root.is_dir():
        return
    n = len(build_train_tile_index(load_split(root, "train")))
    assert n == 108 * 12


def test_stitch_roundtrip_unchanged():
    h, w = 600, 800
    field = np.linspace(0, 1, h * w, dtype=np.float32).reshape(h, w)
    tiles = []
    for win in iter_tile_windows(h, w, 256, 64):
        ph, pw = win.y1 - win.y0, win.x1 - win.x0
        tiles.append((win, field[win.y0 : win.y1, win.x0 : win.x1].copy()))
    back = stitch_probability_tiles(h, w, tiles)
    assert np.max(np.abs(back - field)) < 1e-6
