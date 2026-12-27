from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from app.models.detection_run import DetectionRun
from app.models.scene import SatelliteScene
from app.models.slick import OilSlick
from app.services.detection.production_ml import ProductionMLDetector
from app.services.detection.s1_soft_gate import S1SoftGateDetector
from app.services.detection.service import DetectionService


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_default_detector_invariance():
    """Default PRODUCTION_ML detector and its output remain unchanged."""
    svc = DetectionService()
    det = svc._select_detector("PRODUCTION_ML")
    assert isinstance(det, ProductionMLDetector)
    assert not isinstance(det, S1SoftGateDetector)
    assert det.threshold == pytest.approx(0.70)
    assert det.model_weights_path.replace("\\", "/").endswith(
        "models/best_model/marinex_unet_v1.pt"
    )

    det2 = svc._select_detector("S1_SOFT_GATE")
    assert isinstance(det2, S1SoftGateDetector)

    # Synthetic determinism check for PRODUCTION_ML (CPU, real frozen weights).
    rng = np.random.default_rng(123)
    img = rng.uniform(0, 255, size=(128, 128, 3)).astype(np.float32)
    out_a = det.predict(img)
    out_b = det.predict(img)
    assert out_a["model_name"] == out_b["model_name"] == "unet"
    assert out_a["threshold"] == pytest.approx(0.70)
    assert np.array_equal(out_a["raw_mask"], out_b["raw_mask"])
    assert np.array_equal(out_a["post_mask"], out_b["post_mask"])
    assert np.allclose(out_a["probs"], out_b["probs"], atol=1e-6)


def test_s1_soft_gate_input_validation(tmp_path):
    det = S1SoftGateDetector(device="cpu")

    with pytest.raises(ValueError, match="2-band"):
        det.predict(None)

    with pytest.raises(FileNotFoundError, match="not found"):
        det.predict(tmp_path / "does_not_exist.npz")

    bad_ext = tmp_path / "sample.png"
    bad_ext.write_bytes(b"fake")
    with pytest.raises(ValueError, match="\\.npz"):
        det.predict(bad_ext)

    # Missing img.npy inside npz
    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, foo=np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="img\\.npy"):
        det.predict(bad_npz)

    # Bad spatial size / band count
    for shape in ((256, 256, 2), (2048, 2048), (2048, 2048, 1), (2048, 2048, 3)):
        with pytest.raises(ValueError, match="shape"):
            det.predict(np.zeros(shape, dtype=np.float32))

    # Wrong channel order argument
    valid_arr = np.empty((2048, 2048, 2), dtype=np.float32)
    valid_arr[..., 0] = -30.0
    valid_arr[..., 1] = -20.0
    with pytest.raises(ValueError, match="channel_order"):
        det.predict(valid_arr, channel_order="vv_vh")

    # Non-finite values
    nan_arr = valid_arr.copy()
    nan_arr[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        det.predict(nan_arr)

    # All-invalid (joint zero)
    with pytest.raises(ValueError, match="no valid pixels"):
        det.predict(np.zeros((2048, 2048, 2), dtype=np.float32))

    # Swapped channels [VV, VH] where ch0 median > ch1 median + 1 dB
    swapped = valid_arr[..., ::-1].copy()
    with pytest.raises(ValueError, match="swapped"):
        det.predict(swapped)


def test_s1_soft_gate_non_georeferenced_draws_nothing(db_session, tmp_path):
    scene = SatelliteScene(
        id="scene_s1_nogeo_test",
        source="REAL_S1_V1",
        sensor="C-SAR",
        acquisition_time=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        latitude=0.0,
        longitude=0.0,
        bounding_box=[0.0, 0.0, 1.0, 1.0],
        resolution=10.0,
        file_path=str(tmp_path / "dummy.npz"),
        status="INGESTED",
    )
    db_session.add(scene)
    db_session.commit()

    fake_mask = np.zeros((16, 16), dtype=np.uint8)
    fake_mask[4:10, 4:10] = 1
    fake_probs = fake_mask.astype(np.float32) * 0.85
    fake_pred = {
        "model_name": "S1_SOFT_GATE",
        "model_id": "S1_SOFT_GATE",
        "oil_detected": True,
        "oil_pixels_raw": int(fake_mask.sum()),
        "oil_pixels_post": int(fake_mask.sum()),
        "coverage_percentage": 14.06,
        "confidence": 0.85,
        "threshold": 0.50,
        "georeferenced": False,
        "crs": None,
        "raw_mask": fake_mask,
        "post_mask": fake_mask,
        "probs": fake_probs,
        "polygons": [],
        "scene_proba": {"no_oil": 0.05, "oil": 0.90, "lookalike": 0.05},
        "cpu_seconds": 1.23,
        "meta": {"georeferenced": False, "crs": None, "oil_pixel_count_raw": int(fake_mask.sum())},
        "metadata": {"georeferenced": False, "crs": None},
    }

    svc = DetectionService()
    with patch.object(S1SoftGateDetector, "predict", return_value=fake_pred):
        slicks, run_meta = svc.run_on_scene(
            db=db_session,
            scene_id=scene.id,
            bbox=scene.bounding_box,
            image_source=scene.file_path,
            method="S1_SOFT_GATE",
            confidence_threshold=0.50,
        )

    assert slicks == []
    assert run_meta["georeferenced"] is False
    assert run_meta["crs"] is None
    assert db_session.query(OilSlick).filter(OilSlick.scene_id == scene.id).count() == 0
    run = db_session.query(DetectionRun).filter(DetectionRun.scene_id == scene.id).first()
    assert run is not None
    assert run.metadata_json["georeferenced"] is False
    assert run.metadata_json["crs"] is None


def test_detection_endpoint_rejects_missing_image_no_fallback(client, db_session):
    scene = SatelliteScene(
        id="scene_missing_image_test",
        source="Sentinel-1",
        sensor="C-SAR",
        acquisition_time=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        latitude=19.3,
        longitude=71.4,
        bounding_box=[71.1, 19.1, 71.7, 19.6],
        resolution=10.0,
        file_path="nonexistent/path/missing_scene.png",
        status="INGESTED",
    )
    db_session.add(scene)
    db_session.commit()

    resp = client.post(
        f"/api/v1/detection/run/{scene.id}",
        params={"method": "PRODUCTION_ML"},
    )
    assert resp.status_code == 422
    assert "not found" in resp.json()["detail"].lower()

    resp2 = client.post(
        f"/api/v1/detection/run/{scene.id}",
        params={"method": "S1_SOFT_GATE"},
    )
    assert resp2.status_code == 422
    assert "not found" in resp2.json()["detail"].lower()


def test_s1_soft_gate_checkpoint_hashes():
    det = S1SoftGateDetector(device="cpu")
    det.load_model()
    meta = det.metadata()
    for key, path_key in (
        ("s1_checkpoint_sha256", "s1_checkpoint"),
        ("s1_scene_norm_ref_sha256", "s1_scene_norm_ref"),
        ("classifier_checkpoint_sha256", "classifier_checkpoint"),
    ):
        assert len(meta[key]) == 64
        assert meta[key] == _sha256(Path(meta[path_key]))
