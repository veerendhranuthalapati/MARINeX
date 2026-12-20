"""Restrict legacy synthetic workflows to explicitly designated demo incidents."""
from fastapi import HTTPException

from app.repositories.incident_repo import IncidentRepository


def is_demo_slick(db, slick) -> bool:
    incident_id = getattr(slick, "incident_id", None)
    incident = IncidentRepository.get_by_id(db, incident_id) if incident_id else None
    return bool(incident and (incident.scenario or "").upper() == "DEMO")


def require_demo_slick(db, slick) -> None:
    if not is_demo_slick(db, slick):
        raise HTTPException(status_code=409, detail=(
            "Legacy drift, environmental conditions, and attribution use synthetic demo data. "
            "They are available only for slicks linked to a DEMO incident; use attribution V2 "
            "with validated inputs for an operational investigation."
        ))
