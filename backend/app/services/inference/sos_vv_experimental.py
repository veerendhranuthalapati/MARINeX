"""Backend adapter for experimental SOS VV-only patch inference."""

from __future__ import annotations

import base64
import io
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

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


@lru_cache(maxsize=1)
def _cached_model_bundle() -> Dict[str, Any]:
    _ensure_ml_path()
    from ml.inference.sos_vv import default_checkpoint_path, load_sos_vv_model

    ckpt = settings.sos_vv_checkpoint_abs_path
    device_str = "cuda" if _safe_cuda() else "cpu"
    import torch

    device = torch.device(device_str)
    model, meta = load_sos_vv_model(ckpt, device=device, verify_sha=settings.SOS_VV_VERIFY_CHECKSUM)
    return {"model": model, "meta": meta, "device": device}


def _safe_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def get_model_info() -> Dict[str, Any]:
    try:
        bundle = _cached_model_bundle()
        meta = dict(bundle["meta"])
        meta["device"] = str(bundle["device"])
        meta["input_requirements"] = {
            "dtype": "uint8",
            "size_pixels": [256, 256],
            "channels": "1 or 3 (RGB identical → VV)",
            "format": "PNG upload",
            "compatible_with_production_sar_scenes": False,
        }
        from ml.data.sos.sentinel_vv import MASK_POLICY_VERSION

        meta["preprocessing"] = {
            "normalisation": "divide_by_255",
            "no_sigma0_db_adapter": True,
            "mask_policy_version": MASK_POLICY_VERSION,
        }
        meta["provenance"] = {
            "experiment_dir": "experiments/ml_v2/sos_vv_baseline_seed42",
            "phase0_10_report": "docs/ML_V2_PHASE010_EVALUATION_REPORT.md",
            "recommended_threshold": 0.50,
            "val_metrics_epoch_3": {
                "val_loss": 0.5744,
                "dice": 0.7822,
                "iou": 0.6423,
                "precision": 0.7190,
                "recall": 0.8575,
                "pr_auc": 0.8524,
            },
        }
        meta["experimental"] = True
        meta["production_replacement"] = False
        return meta
    except Exception as e:
        logger.warning("SOS VV model info unavailable: %s", e)
        return {
            "experimental": True,
            "status": "UNAVAILABLE",
            "error": str(e),
            "checkpoint_path": str(settings.sos_vv_checkpoint_abs_path),
        }


def _encode_png_gray(arr: np.ndarray) -> str:
    a = arr
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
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
        scaled = (prob * 255).astype(np.uint8)
        return _encode_png_gray(scaled)
    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def run_patch_inference(
    png_bytes: bytes,
    *,
    threshold: float = 0.50,
    include_visualization: bool = True,
    include_probability_map: bool = False,
    force_cpu: bool = False,
) -> Dict[str, Any]:
    _ensure_ml_path()
    from ml.inference.sos_vv import load_from_bytes, overlay_visualization, predict_sos_vv_patch

    raw = load_from_bytes(png_bytes)
    bundle = _cached_model_bundle()
    model = bundle["model"]
    meta = bundle["meta"]
    device = bundle["device"]

    if force_cpu:
        import torch

        device = torch.device("cpu")
        model = model.to(device)

    out = predict_sos_vv_patch(model, raw, threshold=threshold, device=device)
    prob = out["probability_map"]
    binary = out["binary_mask"]
    input_gray = out["input_image_uint8"]

    response: Dict[str, Any] = {
        "model_id": meta["model_id"],
        "model_version": meta["model_version"],
        "experimental": True,
        "status": "EXPERIMENTAL",
        "threshold": out["threshold"],
        "processing_duration_ms": out["processing_duration_ms"],
        "output_shape": out["output_shape"],
        "preprocessing": out["preprocessing"],
        "provenance": {
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "selected_epoch": meta.get("selected_epoch", 3),
            "parameter_count": meta.get("parameter_count"),
            "training_seed": meta.get("training_seed"),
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
