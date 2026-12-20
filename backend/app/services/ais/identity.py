"""
Vessel Identity Resolution Service (Phase 2).

Handles MMSI reuse, multi-vessel MMSI collisions, IMO anchoring,
and conflicting static registry metadata without merging distinct ships
solely because of matching vessel names.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.schemas.attribution_contracts import AISObservationContract, VesselIdentityContract


def resolve_vessel_identities(
    observations: List[AISObservationContract],
    gfw_enrichments: Optional[Dict[int, VesselIdentityContract]] = None,
) -> Tuple[Dict[str, VesselIdentityContract], Dict[int, str]]:
    """
    Resolve canonical vessel identities from AIS observations + optional GFW registry records.

    Returns:
      - identities: canonical_vessel_id -> VesselIdentityContract
      - mmsi_to_primary_id: mmsi -> canonical_vessel_id (or split by IMO/time when MMSI reused)
    """
    by_mmsi: Dict[int, List[AISObservationContract]] = {}
    for obs in observations:
        by_mmsi.setdefault(obs.mmsi, []).append(obs)

    identities: Dict[str, VesselIdentityContract] = {}
    mmsi_to_id: Dict[int, str] = {}
    gfw_enrichments = gfw_enrichments or {}

    for mmsi, pts in by_mmsi.items():
        pts_sorted = sorted(pts, key=lambda p: p.timestamp_utc)
        imos = sorted({p.imo for p in pts_sorted if p.imo and 1_000_000 <= p.imo <= 9_999_999})
        names = sorted({p.vessel_name.strip() for p in pts_sorted if p.vessel_name and p.vessel_name.strip()})
        sources = sorted({p.source_provider for p in pts_sorted})

        gfw = gfw_enrichments.get(mmsi)
        conflicts: List[str] = list(gfw.identity_conflicts) if gfw else []

        # Detect MMSI reuse: multiple valid distinct IMOs observed on the same MMSI
        if len(imos) > 1:
            conflicts.append(
                f"MMSI {mmsi} observed with multiple IMO numbers ({imos}); possible MMSI reuse or spoofing."
            )
            for imo in imos:
                sub_pts = [p for p in pts_sorted if p.imo == imo]
                vid = f"vessel_imo_{imo}_mmsi_{mmsi}"
                identities[vid] = VesselIdentityContract(
                    vessel_id=vid,
                    mmsi=mmsi,
                    imo=imo,
                    vessel_name=next((p.vessel_name for p in sub_pts if p.vessel_name), f"MMSI {mmsi}"),
                    callsign=next((p.callsign for p in sub_pts if p.callsign), None),
                    vessel_type=gfw.vessel_type if gfw else "Unknown",
                    flag=gfw.flag if gfw else "Unknown",
                    data_source="+".join(sources),
                    valid_from_utc=sub_pts[0].timestamp_utc,
                    valid_to_utc=sub_pts[-1].timestamp_utc,
                    identity_confidence=0.45,
                    identity_conflicts=list(conflicts),
                )
            mmsi_to_id[mmsi] = f"vessel_imo_{imos[-1]}_mmsi_{mmsi}"
            continue

        if len(names) > 1:
            conflicts.append(f"Multiple vessel names reported for MMSI {mmsi}: {names}")

        primary_imo = imos[0] if imos else (gfw.imo if gfw else None)
        if gfw and imos and gfw.imo and imos[0] != gfw.imo:
            conflicts.append(f"AIS IMO {imos[0]} conflicts with GFW registry IMO {gfw.imo}")

        vid = f"vessel_imo_{primary_imo}" if primary_imo else f"vessel_{mmsi}"
        best_name = (
            (gfw.vessel_name if gfw and gfw.vessel_name != f"MMSI {mmsi}" else None)
            or (names[-1] if names else f"MMSI {mmsi}")
        )
        conf = 0.90 if (primary_imo and gfw and not conflicts) else (0.75 if primary_imo else 0.55)
        if conflicts:
            conf = min(conf, 0.50)

        identities[vid] = VesselIdentityContract(
            vessel_id=vid,
            mmsi=mmsi,
            imo=primary_imo,
            vessel_name=best_name,
            callsign=gfw.callsign if gfw else next((p.callsign for p in pts_sorted if p.callsign), None),
            vessel_type=gfw.vessel_type if gfw else "Unknown",
            ship_category=gfw.ship_category if gfw else None,
            length_m=gfw.length_m if gfw else None,
            gross_tonnage=gfw.gross_tonnage if gfw else None,
            flag=gfw.flag if gfw else "Unknown",
            registry_info=gfw.registry_info if gfw else {},
            data_source="+".join(sorted(set(sources + ([gfw.data_source] if gfw else [])))),
            valid_from_utc=pts_sorted[0].timestamp_utc,
            valid_to_utc=pts_sorted[-1].timestamp_utc,
            identity_confidence=round(conf, 3),
            identity_conflicts=conflicts,
        )
        mmsi_to_id[mmsi] = vid

    return identities, mmsi_to_id
