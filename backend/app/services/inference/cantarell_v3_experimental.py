"""Backend adapter for Cantarell-adapted V3 scene inference (800×600)."""

from __future__ import annotations

import base64
import io
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

from app.core.config import settings
from app.core.logging import logger


def _repo_root() -> Path:
    return settings.BASE_DIR.parent


def _ensure_ml_path() -> Path:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _safe_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


@lru_cache(maxsize=1)
def _cached_model_bundle() -> Dict[str, Any]:
    _ensure_ml_path()
    from ml.inference.cantarell_v3 import load_cantarell_v3_model

    ckpt = settings.cantarell_v3_checkpoint_abs_path
    device_str = "cuda" if _safe_cuda() else "cpu"
    import torch

    device = torch.device(device_str)
    model, meta = load_cantarell_v3_model(ckpt, device=device, verify_sha=settings.CANTARELL_V3_VERIFY_CHECKSUM)
    return {"model": model, "meta": meta, "device": device}


def _encode_png_gray(arr: np.ndarray) -> str:
    a = arr if arr.dtype == np.uint8 else (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_png_rgb(arr: np.ndarray) -> str:
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_heatmap(prob: np.ndarray) -> str:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return _encode_png_gray((prob * 255).astype(np.uint8))
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def get_model_info() -> Dict[str, Any]:
    try:
        bundle = _cached_model_bundle()
        meta = dict(bundle["meta"])
        meta["device"] = str(bundle["device"])
        meta["input_requirements"] = {
            "dtype": "uint8",
            "size_pixels": [600, 800],
            "channels": "RGB IMG-RGB (identical → ch0)",
            "format": "PNG upload",
            "compatible_with_production_sar_scenes": False,
            "compatible_with_sos_256_patch": False,
        }
        meta["status"] = "EXPERIMENTAL — CANTARELL-ADAPTED MODEL"
        return meta
    except Exception as e:
        logger.warning("Cantarell V3 model info unavailable: %s", e)
        return {
            "model_id": "marinex-unet-v3-cantarell",
            "experimental": True,
            "status": "UNAVAILABLE",
            "error": str(e),
            "disclaimer": "EXPERIMENTAL — CANTARELL-ADAPTED MODEL",
        }


def run_scene_inference(
    png_bytes: bytes,
    *,
    threshold: float = 0.50,
    include_visualization: bool = True,
    include_probability_map: bool = False,
    force_cpu: bool = False,
) -> Dict[str, Any]:
    _ensure_ml_path()
    from ml.inference.cantarell_v3 import predict_cantarell_scene_from_png_bytes
    from ml.inference.sos_vv import overlay_visualization

    bundle = _cached_model_bundle()
    model = bundle["model"]
    meta = bundle["meta"]
    device = bundle["device"]
    if force_cpu:
        import torch

        device = torch.device("cpu")
        model = model.to(device)

    out = predict_cantarell_scene_from_png_bytes(png_bytes, model, threshold=threshold, device=device)
    prob = out["probability_map"]
    binary = out["binary_mask"]
    input_gray = out["input_image_uint8"]

    response: Dict[str, Any] = {
        "model_id": meta["model_id"],
        "model_version": meta["model_version"],
        "experimental": True,
        "status": "EXPERIMENTAL — CANTARELL-ADAPTED MODEL",
        "threshold": out["threshold"],
        "processing_duration_ms": out["processing_duration_ms"],
        "output_shape": out["output_shape"],
        "preprocessing": meta.get("preprocessing", {}),
        "provenance": {
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "selected_epoch_1based": meta.get("selected_epoch_1based", 15),
            "device": str(device),
        },
        "disclaimer": out["disclaimer"],
        "segmentation": {
            "foreground_pixel_fraction": float(binary.mean()),
            "probability_min": float(prob.min()),
            "probability_max": float(prob.max()),
            "probability_mean": float(prob.mean()),
        },
    }

    if include_visualization:
        viz = overlay_visualization(input_gray, prob, binary, threshold)
        response["visualization"] = {
            "original_png_base64": _encode_png_gray(input_gray),
            "binary_mask_png_base64": _encode_png_gray(binary * 255),
            "probability_heatmap_png_base64": _encode_heatmap(prob),
            "overlay_png_base64": _encode_png_rgb(viz["overlay_rgb"]),
        }
    if include_probability_map:
        response["probability_map"] = {
            "shape": list(prob.shape),
            "dtype": "float32",
            "data_base64": base64.b64encode(prob.astype(np.float32).tobytes()).decode("ascii"),
        }
    return response


def clear_model_cache() -> None:
    _cached_model_bundle.cache_clear()
