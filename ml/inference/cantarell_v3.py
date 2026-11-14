"""
Cantarell-adapted V3 scene segmenter (Phase 0.16 / 0.17).

EXPERIMENTAL — not SOS patch contract; uses 800×600 tiled Cantarell IMG-RGB ch0.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ml.data.external.cantarell_tiles import MASK_POLICY_CANTARELL
from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.models.registry import build_model

MODEL_ID = "marinex-unet-v3-cantarell"
MODEL_VERSION = "CANTARELL_SOS_VV_FINETUNE_V0_EPOCH15"
DEFAULT_THRESHOLD = 0.50
CHECKPOINT_SHA256 = "6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f"
SELECTED_EPOCH_1BASED = 15
SELECTED_EPOCH_0BASED = 14


def default_checkpoint_path(repo_root: Path) -> Path:
    return (
        repo_root
        / "experiments"
        / "ml_v3"
        / "cantarell_sos_finetune_v0"
        / "checkpoints"
        / "checkpoint_best.pt"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cantarell_v3_model(
    checkpoint_path: Path,
    *,
    device: Optional[torch.device] = None,
    verify_sha: bool = True,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"V3 checkpoint missing: {checkpoint_path}")
    digest = sha256_file(checkpoint_path)
    if verify_sha and digest.lower() != CHECKPOINT_SHA256.lower():
        raise ValueError(f"checkpoint SHA256 mismatch (expected {CHECKPOINT_SHA256}, got {digest})")
    device = device or torch.device("cpu")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = state.get("config") or {}
    mcfg = cfg.get("model") or {"name": "unet", "in_channels": 1, "base_features": 32}
    model = build_model(
        mcfg.get("name", "unet"),
        in_channels=int(mcfg.get("in_channels", 1)),
        num_classes=1,
        base_features=int(mcfg.get("base_features", 32)),
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    init_prov = state.get("init_provenance") or {}
    meta = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": digest,
        "selected_epoch_1based": SELECTED_EPOCH_1BASED,
        "selected_epoch_0based": int(state.get("epoch", SELECTED_EPOCH_0BASED)),
        "architecture": mcfg,
        "init_checkpoint_sha256": init_prov.get("sha256"),
        "mask_policy": MASK_POLICY_CANTARELL,
        "preprocessing": {
            "representation": "Cantarell IMG-RGB ch0",
            "normalisation": "divide_by_255",
            "tiling": "256x256 overlap 64 mean stitch",
            "no_sigma0_db": True,
        },
        "default_threshold": DEFAULT_THRESHOLD,
        "experimental": True,
        "status": "EXPERIMENTAL",
        "disclaimer": "EXPERIMENTAL — CANTARELL-ADAPTED MODEL. Not for arbitrary Sentinel-1 Sigma0 scenes.",
    }
    return model, meta


@torch.no_grad()
def predict_cantarell_scene(
    model: torch.nn.Module,
    image_path_or_u8: Any,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    device = device or next(model.parameters()).device
    t0 = time.perf_counter()
    if isinstance(image_path_or_u8, (str, Path)):
        img, imeta = load_sar_uint8_vv(Path(image_path_or_u8))
    else:
        img = np.asarray(image_path_or_u8)
        if img.ndim != 2:
            raise ValueError("expected HxW uint8 VV scene array")
        imeta = {}
    prob = infer_scene_prob(model, img, device)
    binary = (prob >= threshold).astype(np.uint8)
    duration_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "probability_map": prob.astype(np.float32),
        "binary_mask": binary,
        "threshold": float(threshold),
        "input_image_uint8": img,
        "processing_duration_ms": round(duration_ms, 3),
        "output_shape": list(prob.shape),
        "image_meta": imeta,
        "model_id": MODEL_ID,
        "experimental": True,
        "disclaimer": "EXPERIMENTAL — CANTARELL-ADAPTED MODEL",
    }


def predict_cantarell_scene_from_png_bytes(
    png_bytes: bytes,
    model: torch.nn.Module,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    from io import BytesIO

    from PIL import Image

    from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv_from_array

    rgb = np.array(Image.open(BytesIO(png_bytes)))
    img, meta = load_sar_uint8_vv_from_array(rgb)
    return {
        **predict_cantarell_scene(model, img, threshold=threshold, device=device),
        "image_meta": meta,
    }
