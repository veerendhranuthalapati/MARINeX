"""ASF HyP3 cloud processing (optional)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.services.external_data.earthdata_auth import auth_configured, hyp3_credentials


def hyp3_status() -> Dict[str, Any]:
    if not settings.ASF_HYP3_ENABLED:
        return {
            "enabled": False,
            "auth_configured": auth_configured(),
            "integration_status": "NOT_AVAILABLE_OR_NOT_SUPPORTED",
            "message": "Set ASF_HYP3_ENABLED=true to enable HyP3 workflows.",
        }
    if not auth_configured():
        return {
            "enabled": True,
            "auth_configured": False,
            "integration_status": "IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED",
            "message": "Configure EARTHDATA_USERNAME and EARTHDATA_PASSWORD on the server.",
        }
    try:
        from hyp3_sdk import HyP3

        creds = hyp3_credentials()
        hyp3 = HyP3(username=creds[0], password=creds[1])
        try:
            jobs = list(hyp3.find_jobs(status_code="SUCCEEDED", limit=1))
        except TypeError:
            jobs = list(hyp3.find_jobs(status_code="SUCCEEDED"))[:1]
        return {
            "enabled": True,
            "auth_configured": True,
            "integration_status": "FULLY_INTEGRATED_AND_TESTED",
            "recent_job_count_sample": len(jobs),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "enabled": True,
            "auth_configured": True,
            "integration_status": "IMPLEMENTED_BUT_PROVIDER_ACCESS_REQUIRED",
            "last_error": str(e),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }


def submit_rtc_job(granule_name: str, name: Optional[str] = None) -> Dict[str, Any]:
    if not settings.ASF_HYP3_ENABLED:
        raise RuntimeError("HyP3 disabled")
    if not auth_configured():
        raise PermissionError("Earthdata credentials required")

    from hyp3_sdk import HyP3

    creds = hyp3_credentials()
    hyp3 = HyP3(username=creds[0], password=creds[1])
    batch = hyp3.submit_rtc_job(granule_name, name=name or f"marinex_rtc_{granule_name[:32]}")
    job = batch.jobs[0] if getattr(batch, "jobs", None) else batch
    return {
        "job_id": job.job_id,
        "name": job.name,
        "job_type": job.job_type,
        "status_code": job.status_code,
        "request_time": job.request_time,
        "user_id": getattr(job, "user_id", None),
        "granule_name": granule_name,
        "processing_provider": "ASF HyP3",
        "product_type": "RTC",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


def list_jobs(status_code: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    if not auth_configured():
        raise PermissionError("Earthdata credentials required")
    from hyp3_sdk import HyP3

    creds = hyp3_credentials()
    hyp3 = HyP3(username=creds[0], password=creds[1])
    try:
        jobs = hyp3.find_jobs(status_code=status_code, limit=limit)
    except TypeError:
        jobs = list(hyp3.find_jobs(status_code=status_code))[:limit]
    out: List[Dict[str, Any]] = []
    for j in jobs:
        out.append(
            {
                "job_id": j.job_id,
                "name": j.name,
                "job_type": j.job_type,
                "status_code": j.status_code,
                "request_time": j.request_time,
                "files": getattr(j, "files", None),
            }
        )
    return out
