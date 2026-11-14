"""SOS VV experimental inference unit tests (no training)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "checkpoints" / "checkpoint_best.pt"


pytestmark = pytest.mark.skipif(not CKPT.is_file(), reason="SOS VV checkpoint not on disk")


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_preprocess_shape_and_threshold():
    from ml.inference.sos_vv import load_sos_vv_model, parse_uint8_image, predict_sos_vv_patch

    raw = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
    parse_uint8_image(raw)
    model, _ = load_sos_vv_model(CKPT, device=torch.device("cpu"))
    lo = predict_sos_vv_patch(model, raw, threshold=0.5, device=torch.device("cpu"))
    hi = predict_sos_vv_patch(model, raw, threshold=0.9, device=torch.device("cpu"))
    assert lo["output_shape"] == [256, 256]
    assert lo["binary_mask"].shape == (256, 256)
    assert float(lo["binary_mask"].mean()) >= float(hi["binary_mask"].mean())


def test_deterministic_cpu():
    from ml.inference.sos_vv import load_sos_vv_model, predict_sos_vv_patch

    raw = np.full((256, 256), 127, dtype=np.uint8)
    model, _ = load_sos_vv_model(CKPT, device=torch.device("cpu"))
    a = predict_sos_vv_patch(model, raw, device=torch.device("cpu"))
    b = predict_sos_vv_patch(model, raw, device=torch.device("cpu"))
    assert np.allclose(a["probability_map"], b["probability_map"])


def test_invalid_dimensions():
    from ml.inference.sos_vv import parse_uint8_image

    with pytest.raises(ValueError, match="256"):
        parse_uint8_image(np.zeros((128, 128), dtype=np.uint8))


def test_finite_outputs():
    from ml.inference.sos_vv import load_from_bytes, load_sos_vv_model, predict_sos_vv_patch

    raw = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
    model, _ = load_sos_vv_model(CKPT, device=torch.device("cpu"))
    out = predict_sos_vv_patch(model, load_from_bytes(_png_bytes(raw)), device=torch.device("cpu"))
    assert np.isfinite(out["probability_map"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_infer_when_available():
    from ml.inference.sos_vv import load_sos_vv_model, predict_sos_vv_patch

    raw = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
    dev = torch.device("cuda")
    model, _ = load_sos_vv_model(CKPT, device=dev)
    out = predict_sos_vv_patch(model, raw, device=dev)
    assert out["output_shape"] == [256, 256]
