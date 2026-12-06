"""Regression: campaign v2 partial launch container allowlist."""
from pathlib import Path


def test_campaign_v2_partial_container_includes_logs_dir():
    root = Path(__file__).resolve().parents[2]
    src = (root / "scripts/real_s1_train.py").read_text(encoding="utf-8")
    assert '"failed_attempts"' in src
    assert '"supervisor.pid"' in src
    assert '"logs"' in src