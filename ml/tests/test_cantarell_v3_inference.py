"""Cantarell V3 model loader invariants."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0" / "checkpoints" / "checkpoint_best.pt"


@pytest.mark.skipif(not CKPT.is_file(), reason="V3 checkpoint missing")
def test_load_cantarell_v3_sha():
    from ml.inference.cantarell_v3 import CHECKPOINT_SHA256, load_cantarell_v3_model

    model, meta = load_cantarell_v3_model(CKPT, verify_sha=True)
    assert meta["model_id"] == "marinex-unet-v3-cantarell"
    assert meta["checkpoint_sha256"].lower() == CHECKPOINT_SHA256.lower()
    assert model.training is False
