#!/usr/bin/env python3
"""
Reproducible synthetic demonstration of MARINeX V2 Vessel Attribution & Abstention.

Clearly labeled as SYNTHETIC_FIXTURE (never presented as real-world AIS telemetry).
Prints a full SpillEvent, multi-age drift origin, candidate ranking, evidence breakdown,
and an abstention demonstration on an unverified upstream detection.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.attribution_contracts import AISObservationContract, EventValidationTier
from app.services.ais.composite_provider import CompositeAISProvider
from app.services.ais.csv_provider import CSVAISProvider
from app.services.attribution.investigation_service import AttributionInvestigationService
from app.services.reporting.generator import ReportGeneratorService
from app.services.spill_event.service import SpillEventService


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_acq = datetime(2026, 3, 1, 6, 0, tzinfo=timezone.utc)
    slick = SimpleNamespace(
        id="slick_demo_v2_001",
        scene_id="scene_demo_v2_001",
        geometry={
            "type": "Polygon",
            "coordinates": [[[71.33, 19.24], [71.36, 19.24], [71.36, 19.27], [71.33, 19.27], [71.33, 19.24]]],
        },
        centroid=[71.345, 19.255],
        area_km2=8.9,
        perimeter_km=12.4,
        compactness=0.73,
        length_km=3.8,
        width_km=2.4,
        orientation_deg=42.0,
        confidence=0.88,
        detection_method="SYNTHETIC_DEMO",
        detected_at=t_acq,
        attributes={"fragment_count": 1},
    )
    scene = SimpleNamespace(
        id="scene_demo_v2_001",
        source="Synthetic Sentinel-1 Demo Fixture",
        sensor="C-SAR",
        acquisition_time=t_acq,
        resolution=10.0,
        metadata_json={"georeferenced": True, "crs": "EPSG:4326", "human_validated": True},
    )

    csv_ais = CSVAISProvider()
    comp = CompositeAISProvider(primary_track_provider=csv_ais)
    svc = AttributionInvestigationService(ais_provider=comp)

    event_ok = SpillEventService.build_from_slick_and_scene(
        slick=slick,
        scene=scene,
        validation_tier=EventValidationTier.HUMAN_REVIEWED_DETECTION,
        age_hours=[2.0, 4.0, 6.0],
    )
    res = svc.run_for_event(event=event_ok, allow_demo_env_fallback=True, persist=False)
    print(ReportGeneratorService.generate_v2_forensic_markdown(res))
    print("\n" + "=" * 72 + "\n")

    # Abstention check on UNVERIFIED_MODEL_DETECTION
    event_unverified = SpillEventService.build_from_slick_and_scene(
        slick=slick,
        scene=scene,
        validation_tier=EventValidationTier.UNVERIFIED_MODEL_DETECTION,
        age_hours=[2.0, 4.0],
    )
    res_abs = svc.run_for_event(event=event_unverified, allow_demo_env_fallback=True, persist=False)
    print(
        f"Unverified-detection abstention check -> conclusion={res_abs['run'].conclusion}, "
        f"reason={res_abs['run'].abstention_reason.value}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
