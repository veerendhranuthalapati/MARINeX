"""Central external data source registry and safe connectivity probes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import httpx

from app.core.config import settings
from app.services.external_data.earthdata_auth import auth_configured
from app.services.external_data.asf_service import asf_package_available


GIBS_WMS_CAPABILITIES = (
    "https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi"
    "?SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0"
)


def _entry(
    source_id: str,
    provider: str,
    service_name: str,
    *,
    dataset_id: str = "",
    auth_required: bool,
    enabled: bool,
    integration_status: str,
    documentation_url: str,
    citation: str = "",
    last_error: str | None = None,
    connectivity_tested: bool = False,
) -> Dict[str, Any]:
    return {
        "source_id": source_id,
        "provider": provider,
        "service_name": service_name,
        "dataset_id": dataset_id,
        "dataset_version": "",
        "authentication_required": auth_required,
        "enabled": enabled,
        "integration_status": integration_status,
        "availability_status": "UNKNOWN" if not connectivity_tested else ("OK" if not last_error else "ERROR"),
        "last_successful_access": None,
        "last_error": last_error,
        "documentation_url": documentation_url,
        "data_citation": citation,
        "connectivity_tested": connectivity_tested,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def list_sources(probe: bool = True) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []

    asf_ok = asf_package_available()
    asf_err = None
    asf_tested = False
    if probe and asf_ok:
        try:
            from app.services.external_data.asf_service import probe_asf_search

            probe_asf_search()
            asf_tested = True
        except Exception as e:
            asf_err = str(e)
            asf_tested = True

    sources.append(
        _entry(
            "asf_search",
            "ASF",
            "asf_search",
            auth_required=False,
            enabled=asf_ok,
            integration_status="FULLY_INTEGRATED_AND_TESTED" if asf_ok and not asf_err else "NOT_AVAILABLE_OR_NOT_SUPPORTED",
            documentation_url="https://docs.asf.alaska.edu/asf_search/basics/",
            last_error=asf_err,
            connectivity_tested=asf_tested,
        )
    )

    hyp3_status = "IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED"
    if not settings.ASF_HYP3_ENABLED:
        hyp3_status = "NOT_AVAILABLE_OR_NOT_SUPPORTED"
    sources.append(
        _entry(
            "hyp3",
            "ASF",
            "HyP3",
            auth_required=True,
            enabled=settings.ASF_HYP3_ENABLED,
            integration_status=hyp3_status,
            documentation_url="https://hyp3-docs.asf.alaska.gov/",
            last_error=None if auth_configured() or not settings.ASF_HYP3_ENABLED else "Earthdata credentials not configured",
            connectivity_tested=False,
        )
    )

    oscar_status = "IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED" if settings.NASA_OSCAR_ENABLED else "NOT_AVAILABLE_OR_NOT_SUPPORTED"
    sources.append(
        _entry(
            "oscar",
            "NASA PO.DAAC",
            "OSCAR L4 NRT",
            dataset_id=settings.NASA_OSCAR_SHORT_NAME,
            auth_required=True,
            enabled=settings.NASA_OSCAR_ENABLED,
            integration_status=oscar_status,
            documentation_url="https://podaac.jpl.nasa.gov/dataset/OSCAR_L4_OC_NRT_V2.0",
            citation="10.5067/OSCAR-25N20",
            last_error=None if auth_configured() or not settings.NASA_OSCAR_ENABLED else "Earthdata credentials not configured",
            connectivity_tested=False,
        )
    )

    harmony_status = "IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED" if settings.NASA_HARMONY_ENABLED else "NOT_AVAILABLE_OR_NOT_SUPPORTED"
    sources.append(
        _entry(
            "harmony",
            "NASA",
            "Harmony",
            dataset_id=settings.NASA_OSCAR_COLLECTION_ID,
            auth_required=True,
            enabled=settings.NASA_HARMONY_ENABLED,
            integration_status=harmony_status,
            documentation_url="https://harmony.earthdata.nasa.gov/docs",
            connectivity_tested=False,
        )
    )

    gibs_err = None
    gibs_tested = False
    if probe and settings.NASA_GIBS_ENABLED:
        try:
            with httpx.Client(timeout=20.0) as client:
                r = client.get(GIBS_WMS_CAPABILITIES)
                r.raise_for_status()
            gibs_tested = True
        except Exception as e:
            gibs_err = str(e)
            gibs_tested = True

    sources.append(
        _entry(
            "gibs",
            "NASA",
            "GIBS WMS",
            auth_required=False,
            enabled=settings.NASA_GIBS_ENABLED,
            integration_status="FULLY_INTEGRATED_AND_TESTED" if gibs_tested and not gibs_err else "IMPLEMENTED_BUT_PROVIDER_ACCESS_REQUIRED",
            documentation_url="https://nasa-gibs.github.io/gibs-api-docs/",
            last_error=gibs_err,
            connectivity_tested=gibs_tested,
        )
    )

    sources.extend(
        [
            _entry(
                "giovanni",
                "NASA GES DISC",
                "Giovanni",
                auth_required=True,
                enabled=True,
                integration_status="EXTERNAL_RESEARCH_LINK_ONLY",
                documentation_url="https://giovanni.earthdata.nasa.gov/",
            ),
            _entry(
                "opensciencelab",
                "ASF",
                "OpenScienceLab",
                auth_required=True,
                enabled=True,
                integration_status="EXTERNAL_RESEARCH_LINK_ONLY",
                documentation_url="https://opensarlab.asf.alaska.edu/",
            ),
            _entry(
                "asf_vertex",
                "ASF",
                "Vertex (web UI)",
                auth_required=False,
                enabled=True,
                integration_status="EXTERNAL_RESEARCH_LINK_ONLY",
                documentation_url="https://search.asf.alaska.edu/",
            ),
        ]
    )

    return sources
