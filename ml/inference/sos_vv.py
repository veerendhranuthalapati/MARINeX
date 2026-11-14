"""
Experimental SOS Sentinel VV-only patch inference (Phase 0.11).

Training-time preprocessing only (divide_by_255, RGB collapse). Not for REAL_S1 Sigma0.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ml.data.sos.sentinel_vv import MASK_POLICY_VERSION, preprocess_image_array
from ml.models.registry import build_model

MODEL_ID = "marinex-sos-vv-experimental-v0.11"
MODEL_VERSION = "SOS_VV_BASELINE_SEED42_EPOCH3"
DEFAULT_THRESHOLD = 0.50
EXPECTED_SHAPE = (256, 256)
CHECKPOINT_SHA256 = "b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468"

_RELEASE_MANIFEST_NAME = "model_release_manifest.json"


@dataclass(frozen=True)
class SosVvPreprocessContract:
    input_dtype: str = "uint8"
    spatial_size: Tuple[int, int] = EXPECTED_SHAPE
    channels: str = "1 (VV) or 3 (identical RGB collapsed to VV)"
    normalisation: str = "divide_by_255"
    mask_policy_version: str = MASK_POLICY_VERSION
    no_sigma0_db: bool = True
    no_dual_pol_fabrication: bool = True


def default_checkpoint_path(repo_root: Path) -> Path:
    return repo_root / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "checkpoints" / "checkpoint_best.pt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parse_uint8_image(raw: np.ndarray) -> np.ndarray:
    """Validate SOS patch layout before preprocessing."""
    if raw.dtype != np.uint8:
        raise ValueError(f"expected uint8 input, got {raw.dtype}")
    if raw.ndim not in (2, 3):
        raise ValueError(f"expected HxW or HxWxC, got shape {raw.shape}")
    h, w = raw.shape[:2]
    if (h, w) != EXPECTED_SHAPE:
        raise ValueError(f"expected {EXPECTED_SHAPE[0]}x{EXPECTED_SHAPE[1]}, got {h}x{w}")
    if raw.ndim == 3 and raw.shape[2] not in (1, 3):
        raise ValueError(f"unsupported channel count {raw.shape[2]}")
    return raw


def preprocess_for_inference(raw_uint8: np.ndarray) -> Tuple[torch.Tensor, Dict[str, Any]]:
    raw = parse_uint8_image(raw_uint8)
    gray, meta = preprocess_image_array(raw)
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).float()
    meta["original_shape"] = list(raw.shape)
    meta["preprocess_contract"] = SosVvPreprocessContract().__dict__
    return tensor, meta


def load_sos_vv_model(
    checkpoint_path: Path,
    *,
    device: Optional[torch.device] = None,
    verify_sha: bool = True,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SOS VV checkpoint missing: {checkpoint_path}")
    digest = sha256_file(checkpoint_path)
    if verify_sha and digest != CHECKPOINT_SHA256:
        raise ValueError(
            f"checkpoint SHA256 mismatch (expected {CHECKPOINT_SHA256}, got {digest})"
        )
    device = device or torch.device("cpu")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = state.get("config") or {}
    mcfg = cfg.get("model") or {}
    model = build_model(
        mcfg.get("name", "unet"),
        in_channels=int(mcfg.get("in_channels", 1)),
        num_classes=1,
        base_features=int(mcfg.get("base_features", 32)),
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    meta = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": digest,
        "selected_epoch": 3,
        "architecture": mcfg,
        "parameter_count": _count_parameters(model),
        "training_seed": cfg.get("seed", 42),
        "default_threshold": DEFAULT_THRESHOLD,
        "evaluation_scope": cfg.get("evaluation_scope", "PATCH_LEVEL_SOS_VALIDATION"),
        "experimental": True,
        "status": "EXPERIMENTAL",
    }
    return model, meta


@torch.no_grad()
def predict_sos_vv_patch(
    model: torch.nn.Module,
    raw_uint8: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    device = device or next(model.parameters()).device
    t0 = time.perf_counter()
    x, prep_meta = preprocess_for_inference(raw_uint8)
    x = x.to(device)
    logits = model(x)
    prob = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
    if not np.isfinite(prob).all():
        raise RuntimeError("non-finite model outputs")
    binary = (prob >= threshold).astype(np.uint8)
    duration_ms = (time.perf_counter() - t0) * 1000.0
    preserved = np.asarray(raw_uint8)
    if preserved.ndim == 2:
        display = preserved
    else:
        display = preserved[:, :, 0]
    return {
        "probability_map": prob.astype(np.float32),
        "binary_mask": binary,
        "threshold": float(threshold),
        "input_image_uint8": display,
        "preprocessing": prep_meta,
        "processing_duration_ms": round(duration_ms, 3),
        "output_shape": list(prob.shape),
        "experimental": True,
        "disclaimer": (
            "EXPERIMENTAL SOS VV-only patch model. Patch-level SOS validation metrics only; "
            "not operational production detection on Sentinel-1 Sigma0 scenes."
        ),
    }


def overlay_visualization(
    input_gray: np.ndarray,
    prob: np.ndarray,
    binary: np.ndarray,
    threshold: float,
) -> Dict[str, np.ndarray]:
    """RGBA-friendly arrays for UI (no file IO)."""
    base = input_gray.astype(np.float32) / 255.0
    heat = prob.astype(np.float32)
    overlay = np.stack([base, base, base], axis=-1)
    overlay[..., 0] = np.clip(overlay[..., 0] + binary.astype(np.float32) * 0.35, 0, 1)
    overlay[..., 2] = np.clip(overlay[..., 2] + heat * 0.25, 0, 1)
    return {
        "input_gray": base,
        "probability_heatmap": heat,
        "binary_mask": binary.astype(np.float32),
        "overlay_rgb": overlay,
        "threshold": np.full_like(heat, threshold, dtype=np.float32),
    }


def load_from_bytes(png_bytes: bytes) -> np.ndarray:
    img = Image.open(__import__("io").BytesIO(png_bytes))
    return np.array(img.convert("RGB") if img.mode != "L" else img)
