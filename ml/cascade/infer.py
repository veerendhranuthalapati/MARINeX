"""Frozen S1 / A1b VAL inference and 2048 map reconstruction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ml.cascade.scene_score import SCENE_SCORES, scene_score
from ml.data.real.scene_norm import normalize_scene
from ml.models.unet import UNetBaseline

ROOT = Path(__file__).resolve().parents[2]
S1_CKPT = ROOT / "experiments/real_s1/copilot_S1_scene_median_seed42/checkpoints/checkpoint_best.pt"
S1_REF = ROOT / "experiments/real_s1/copilot_S1_scene_median_seed42/scene_norm_ref.json"
A1B_CKPT = ROOT / "experiments/runs_new/screen_2026-12-25/A1b/epoch_007/best.pt"
TILE = 256


def load_s1(device: str) -> torch.nn.Module:
    ck = torch.load(S1_CKPT, map_location="cpu", weights_only=False)
    model = UNetBaseline(in_channels=2, num_classes=1, base_features=32)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval()


def load_a1b(device: str) -> torch.nn.Module:
    ck = torch.load(A1B_CKPT, map_location="cpu", weights_only=False)
    state = ck["model"]
    stripped = {k[4:] if k.startswith("net.") else k: v for k, v in state.items()}
    model = UNetBaseline(in_channels=2, num_classes=1, base_features=32)
    model.load_state_dict(stripped)
    return model.to(device).eval()


def prepare_segmenter_image(img: np.ndarray, kind: str, refs: tuple[float, float] | None) -> np.ndarray:
    if kind == "s1":
        if refs is None:
            raise ValueError("S1 inference needs TRAIN scene-median references")
        normed, _, _ = normalize_scene(img, refs)
        return normed
    if kind == "a1b":
        return np.clip(img, -50.0, 10.0).astype(np.float32, copy=False)
    raise ValueError(f"unknown segmenter {kind}")


def load_s1_refs() -> tuple[float, float]:
    import json

    saved = json.loads(S1_REF.read_text(encoding="utf-8"))
    return float(saved["ref_ch0"]), float(saved["ref_ch1"])


@torch.inference_mode()
def reconstruct_map(model: torch.nn.Module, img: np.ndarray, device: str, batch_size: int = 8) -> np.ndarray:
    tiles = (
        img.reshape(8, TILE, 8, TILE, 2)
        .transpose(0, 2, 1, 3, 4)
        .reshape(64, TILE, TILE, 2)
    )
    x = torch.from_numpy(np.ascontiguousarray(tiles)).permute(0, 3, 1, 2)
    maps = []
    for chunk in x.split(batch_size):
        logits = model(chunk.to(device))
        maps.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
    prob = np.concatenate(maps).reshape(8, 8, TILE, TILE).transpose(0, 2, 1, 3).reshape(2048, 2048)
    return prob.astype(np.float32, copy=False)


def score_map(prob: np.ndarray) -> dict[str, float]:
    return {name: scene_score(prob, name) for name in SCENE_SCORES}
