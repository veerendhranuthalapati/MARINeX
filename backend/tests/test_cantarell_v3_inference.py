"""Cantarell V3 experimental API tests (CPU)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0" / "checkpoints" / "checkpoint_best.pt"


@pytest.fixture
def client():
    from app.main import app

    return TestClient(app)


@pytest.mark.skipif(not CKPT.is_file(), reason="V3 checkpoint missing")
def test_cantarell_v3_info(client):
    r = client.get("/api/v1/ml/cantarell-v3/experimental/info")
    assert r.status_code == 200
    data = r.json()
    assert data["experimental"] is True
    assert "CANTARELL" in data["status"].upper() or data.get("model_id") == "marinex-unet-v3-cantarell"
    assert data.get("checkpoint_sha256")


@pytest.mark.skipif(not CKPT.is_file(), reason="V3 checkpoint missing")
def test_cantarell_v3_infer_sample(client):
    import os

    root = Path(os.environ.get("MARINEX_DATA_ROOT", Path.home() / "marinex_data"))
    img = root / "external_validation" / "cantarell_2020" / "IMAGES" / "IMG-RGB"
    pngs = list(img.glob("*.png"))
    if not pngs:
        pytest.skip("Cantarell sample PNG missing")
    body = pngs[0].read_bytes()
    r = client.post(
        "/api/v1/ml/cantarell-v3/experimental/infer",
        files={"file": ("scene.png", body, "image/png")},
        params={"force_cpu": True, "threshold": 0.5},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["model_id"] == "marinex-unet-v3-cantarell"
    assert data["output_shape"] == [600, 800]
