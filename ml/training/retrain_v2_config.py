"""Shared retrain v2 campaign training budget (single source for scripts + dashboard)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML = ROOT / "configs" / "training" / "retrain_v2.yaml"


def load_retrain_v2_budget(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_YAML
    if not p.is_file():
        return {
            "max_epochs": 30,
            "early_stopping_patience": 6,
            "campaign_runs": ["R0", "R1", "R2", "R3", "R4", "R5"],
        }
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {
        "max_epochs": int(data.get("max_epochs", 30)),
        "early_stopping_patience": int(data.get("early_stopping_patience", 6)),
        "campaign_runs": list(data.get("campaign_runs") or ["R0", "R1", "R2", "R3", "R4", "R5"]),
    }