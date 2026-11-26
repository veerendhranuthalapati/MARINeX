"""Experimental SOS VV inference API tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "checkpoints" / "checkpoint_best.pt"


def _patch_png() -> bytes:
    arr = np.random.RandomState(0).randint(0, 255, (256, 256), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(not CKPT.is_file(), reason="checkpoint missing")
def test_sos_vv_info(client):
    r = client.get("/api/v1/ml/sos-vv/experimental/info")
    assert r.status_code == 200
    data = r.json()
    assert data["experimental"] is True
    assert data["checkpoint_sha256"]


@pytest.mark.skipif(not CKPT.is_file(), reason="checkpoint missing")
def test_sos_vv_infer_cpu(client):
    r = client.post(
        "/api/v1/ml/sos-vv/experimental/infer",
        params={"threshold": 0.5, "force_cpu": True},
        files={"file": ("patch.png", _patch_png(), "image/png")},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["experimental"] is True
    assert data["output_shape"] == [256, 256]
    assert data["visualization"]["probability_heatmap_png_base64"]


def test_sos_vv_invalid_size(client):
  if not CKPT.is_file():
      pytest.skip("checkpoint missing")
  small = np.zeros((64, 64), dtype=np.uint8)
  buf = io.BytesIO()
  Image.fromarray(small).save(buf, format="PNG")
  r = client.post(
      "/api/v1/ml/sos-vv/experimental/infer",
      params={"force_cpu": True},
      files={"file": ("bad.png", buf.getvalue(), "image/png")},
  )
  assert r.status_code == 422


@pytest.mark.skipif(not CKPT.is_file(), reason="checkpoint missing")
def test_production_ml_card_unchanged(client):
    r = client.get("/api/v1/ml/card")
    assert r.status_code == 200
    assert r.json()["production_model"]["model_name"] == "marinex-unet-v1.0.0"
