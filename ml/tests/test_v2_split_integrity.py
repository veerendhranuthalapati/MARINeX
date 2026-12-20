"""V2 split integrity when frozen artifacts exist."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.data.real import scene

ROOT = Path(__file__).resolve().parents[2]
V2_SPLIT = ROOT / "data/splits/real_s1_v2_split.json"


@pytest.mark.skipif(not V2_SPLIT.is_file(), reason="V2 split not frozen yet")
def test_v2_no_leakage():
    data = json.loads(V2_SPLIT.read_text(encoding="utf-8"))
    assert scene.assert_no_leakage(data) is True


@pytest.mark.skipif(not V2_SPLIT.is_file(), reason="V2 split not frozen yet")
def test_v2_locked_test_count():
    data = json.loads(V2_SPLIT.read_text(encoding="utf-8"))
    assert len(data["splits"]["locked_test"]) == 450