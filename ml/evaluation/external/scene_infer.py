"""Scene-level tiled inference with frozen SOS VV model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ml.evaluation.external.tiling import extract_tile_padded, iter_tile_windows, stitch_probability_tiles
from ml.inference.sos_vv import preprocess_for_inference

if TYPE_CHECKING:
    pass


@torch.no_grad()
def infer_scene_prob(
    model: torch.nn.Module,
    image_u8: np.ndarray,
    device: torch.device,
    overlap: int = 64,
) -> np.ndarray:
    h, w = image_u8.shape
    tiles = []
    for win in iter_tile_windows(h, w, tile=256, overlap=overlap):
        tile_u8 = extract_tile_padded(image_u8, win)
        tensor, _ = preprocess_for_inference(tile_u8)
        prob = torch.sigmoid(model(tensor.to(device))).squeeze().cpu().numpy()
        tiles.append((win, prob.astype(np.float32)))
    return stitch_probability_tiles(h, w, tiles)
