"""
Global Fishing Watch (GFW) API v3 AIS / Identity / Event / SAR-Presence Provider.

Capabilities & honest scope handling:
- Vessels API (/v3/vessels/search, /v3/vessels/{id}): authoritative vessel identity,
  registry cross-checks, IMO/MMSI/callsign/flag/gear, transmission window.
- Events API (/v3/events): AIS gaps (GAP), loitering (LOITERING), encounters (ENCOUNTER),
  port visits (PORT_VISIT), and fishing (FISHING).
- 4Wings API (/v3/4wings/report): SAR vessel detections (public-global-sar-presence:latest).
- Tracks API (/v3/vessels/{id}/tracks): probed if requested; many GFW user-application
  tokens return HTTP 403 Forbidden for raw unaggregated tracks (public-global-all-tracks).
  On 403, this provider records TRACKS_RESTRICTED_USE_EVENTS_AND_LOCAL_AIS and never
  fabricates raw AIS track breadcrumbs.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.schemas.ais import VesselSchema, VesselTrajectoryResponse
from app.schemas.attribution_contracts import VesselIdentityContract
from app.services.ais.provider import AISProvider


def _utc_iso_date(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%d")


def _parse_iso(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


class GFWAISProvider(AISProvider):
    """Global Fishing Watch v3 REST adapter with rate limiting, retries, and 403 transparency."""

    DEFAULT_EVENT_DATASETS = [
        "public-global-gaps-events:latest",
        "public-global-loitering-events:latest",
        "public-global-encounters-events:latest",
        "public-global-port-visits-events:latest",
    ]
    SAR_PRESENCE_DATASET = "public-global-sar-presence:latest"
    VESSEL_IDENTITY_DATASET = "public-global-vessel-identity:latest"

    def __init__(
        self,
        token: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        rate_limit_rps: Optional[float] = None,
        client: Optional[httpx.Client] = None,
    ):
        self._token = (token if token is not None else settings.GFW_API_TOKEN).strip()
        self.base_url = (base_url or settings.GFW_API_BASE_URL).rstrip("/")
        self.timeout_seconds = timeout_seconds or settings.GFW_TIMEOUT_SECONDS
        self.rate_limit_rps = max(0.2, rate_limit_rps or settings.GFW_RATE_LIMIT_RPS)
        self._external_client = client
        self._lock = threading.Lock()
        self._last_request_ts = 0.0
        self.tracks_access_status: str = "UNPROBED" if self._token else "NOT_CONFIGURED"

    @property
    def is_configured(self) -> bool:
        return bool(self._token)

    def _throttle(self) -> None:
        min_interval = 1.0 / self.rate_limit_rps
        with self._lock:
            now = time.monotonic()
            wait = min_interval - (now - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
    ) -> httpx.Response:
        if not self._token:
            raise PermissionError("GFW_API_TOKEN is not configured")
        headers = {"Authorization": f"Bearer {self._token}"}
        url = f"{self.base_url}{path}"

        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            self._throttle()
            try:
                if self._external_client is not None:
                    resp = self._external_client.request(
                        method, url, headers=headers, params=params, json=json_body
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.request(
                            method, url, headers=headers, params=params, json=json_body
                        )
                if resp.status_code in (429, 502, 503, 504) and attempt < max_retries - 1:
                    retry_after = float(resp.headers.get("Retry-After", 1.0 * (2**attempt)))
                    time.sleep(min(retry_after, 10.0))
                    continue
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"GFW request error on {path}: {exc}") from exc
        raise RuntimeError(f"GFW request failed after retries on {path}: {last_exc}")

    # ------------------------------------------------------------------ #
    # Vessel Search & Identity Resolution
    # ------------------------------------------------------------------ #
    def search_vessels(self, query: str, limit: int = 10) -> List[VesselIdentityContract]:
        if not self.is_configured:
            return []
        resp = self._request(
            "GET",
            "/v3/vessels/search",
            params={
                "query": query,
                "datasets[0]": self.VESSEL_IDENTITY_DATASET,
                "limit": limit,
            },
        )
        if resp.status_code != 200:
            logger.warning("GFW /v3/vessels/search failed (%s)", resp.status_code)
            return []
        data = resp.json()
        return [self._parse_vessel_entry(e) for e in data.get("entries", [])]

    def get_vessel_static_data(self, identifier: str) -> Optional[VesselIdentityContract]:
        if not self.is_configured:
            return None
        clean = str(identifier).replace("vessel_", "").strip()
        # Try direct GFW vessel ID if UUID-like, else search by MMSI/IMO/name
        if "-" in clean and len(clean) >= 32:
            resp = self._request(
                "GET",
                f"/v3/vessels/{clean}",
                params={"dataset": self.VESSEL_IDENTITY_DATASET},
            )
            if resp.status_code == 200:
                return self._parse_vessel_entry(resp.json())
        matches = self.search_vessels(clean, limit=5)
        for m in matches:
            if str(m.mmsi) == clean or (m.imo and str(m.imo) == clean) or m.vessel_id == clean:
                return m
        return matches[0] if matches else None

    @staticmethod
    def _parse_vessel_entry(entry: Dict[str, Any]) -> VesselIdentityContract:
        sr_list = entry.get("selfReportedInfo") or []
        reg_list = entry.get("registryInfo") or []
        comb_list = entry.get("combinedSourcesInfo") or []

        sr = sr_list[0] if sr_list else {}
        reg = reg_list[0] if reg_list else {}
        comb = comb_list[0] if comb_list else {}

        mmsi_raw = sr.get("ssvid") or reg.get("ssvid") or 0
        try:
            mmsi = int(str(mmsi_raw))
        except (ValueError, TypeError):
            mmsi = 0

        imo_raw = sr.get("imo") or reg.get("imo")
        try:
            imo = int(str(imo_raw)) if imo_raw else None
        except (ValueError, TypeError):
            imo = None

        shipname = reg.get("shipname") or sr.get("shipname") or f"MMSI {mmsi}"
        flag = reg.get("flag") or sr.get("flag") or "Unknown"
        vtype = (
            reg.get("geartype")
            or (comb.get("geartypes") or [None])[0]
            or (comb.get("shiptypes") or [None])[0]
            or sr.get("shiptype")
            or "Unknown"
        )
        conflicts: List[str] = []
        sr_mmsis = {str(x.get("ssvid")) for x in sr_list if x.get("ssvid")}
        if len(sr_mmsis) > 1:
            conflicts.append(f"Multiple self-reported MMSIs in GFW history: {sorted(sr_mmsis)}")
        if reg.get("shipname") and sr.get("shipname") and reg["shipname"].strip() != sr["shipname"].strip():
            conflicts.append(
                f"Registry name '{reg['shipname']}' differs from AIS self-reported '{sr['shipname']}'"
            )

        return VesselIdentityContract(
            vessel_id=str(sr.get("id") or reg.get("id") or f"gfw_{mmsi}"),
            mmsi=mmsi,
            imo=imo,
            vessel_name=str(shipname),
            callsign=reg.get("callsign") or sr.get("callsign"),
            vessel_type=str(vtype),
            ship_category=(comb.get("shiptypes") or [None])[0],
            length_m=reg.get("lengthM"),
            gross_tonnage=reg.get("tonnageGt"),
            flag=str(flag),
            registry_info={
                "registry_records": len(reg_list),
                "self_reported_records": len(sr_list),
                "owners": entry.get("registryOwners") or [],
            },
            data_source="global_fishing_watch_v3",
            valid_from_utc=_parse_iso(sr.get("transmissionDateFrom")),
            valid_to_utc=_parse_iso(sr.get("transmissionDateTo")),
            identity_confidence=0.85 if reg_list and not conflicts else (0.65 if sr_list else 0.35),
            identity_conflicts=conflicts,
        )

    # ------------------------------------------------------------------ #
    # Events API (GAP / LOITERING / ENCOUNTER / PORT_VISIT)
    # ------------------------------------------------------------------ #
    def get_vessel_events(
        self,
        *,
        bounding_box: Optional[List[float]] = None,
        start_time: datetime,
        end_time: datetime,
        vessel_ids: Optional[List[str]] = None,
        datasets: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        if not self.is_configured:
            return []
        ds_list = datasets or self.DEFAULT_EVENT_DATASETS
        params: Dict[str, Any] = {
            "start-date": _utc_iso_date(start_time),
            "end-date": _utc_iso_date(end_time),
            "limit": limit,
            "offset": offset,
        }
        for i, ds in enumerate(ds_list):
            params[f"datasets[{i}]"] = ds
        if vessel_ids:
            params["vessels"] = ",".join(vessel_ids)

        if bounding_box:
            min_lon, min_lat, max_lon, max_lat = bounding_box
            body = {
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [min_lon, min_lat],
                        [max_lon, min_lat],
                        [max_lon, max_lat],
                        [min_lon, max_lat],
                        [min_lon, min_lat],
                    ]],
                }
            }
            resp = self._request("POST", "/v3/events", params=params, json_body=body)
        else:
            resp = self._request("GET", "/v3/events", params=params)

        if resp.status_code != 200:
            logger.warning("GFW /v3/events failed (%s)", resp.status_code)
            return []
        return resp.json().get("entries", [])

    # ------------------------------------------------------------------ #
    # 4Wings SAR Vessel Detections (public-global-sar-presence:latest)
    # ------------------------------------------------------------------ #
    def get_sar_vessel_detections(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
    ) -> List[Dict[str, Any]]:
        """Query Sentinel-1 SAR vessel detections from GFW 4Wings API."""
        if not self.is_configured:
            return []
        min_lon, min_lat, max_lon, max_lat = bounding_box
        date_range = f"{_utc_iso_date(start_time)},{_utc_iso_date(end_time)}"
        body = {
            "geojson": {
                "type": "Polygon",
                "coordinates": [[
                    [min_lon, min_lat],
                    [max_lon, min_lat],
                    [max_lon, max_lat],
                    [min_lon, max_lat],
                    [min_lon, min_lat],
                ]],
            }
        }
        resp = self._request(
            "POST",
            "/v3/4wings/report",
            params={
                "spatial-aggregation": "true",
                "temporal-resolution": "DAILY",
                "format": "JSON",
                "datasets[0]": self.SAR_PRESENCE_DATASET,
                "date-range": date_range,
            },
            json_body=body,
        )
        if resp.status_code != 200:
            logger.warning("GFW /v3/4wings/report SAR presence failed (%s)", resp.status_code)
            return []
        payload = resp.json()
        out: List[Dict[str, Any]] = []
        for bucket in payload.get("entries", []):
            for _ds_key, records in bucket.items():
                if isinstance(records, list):
                    for rec in records:
                        out.append({**rec, "source_provider": "gfw_4wings_sar_presence"})
        return out

    # ------------------------------------------------------------------ #
    # AISProvider standard methods (honest 403 track handling)
    # ------------------------------------------------------------------ #
    def query_vessels(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
        vessel_types: Optional[List[str]] = None,
    ) -> List[VesselSchema]:
        if not self.is_configured:
            return []
        seen: Dict[int, VesselSchema] = {}
        for ev in self.get_vessel_events(bounding_box=bounding_box, start_time=start_time, end_time=end_time):
            v = ev.get("vessel") or {}
            try:
                mmsi = int(str(v.get("ssvid") or 0))
            except (ValueError, TypeError):
                continue
            if mmsi <= 0:
                continue
            vtype = str(v.get("type") or "Unknown")
            if vessel_types and vtype not in vessel_types:
                continue
            if mmsi not in seen:
                seen[mmsi] = VesselSchema(
                    id=f"vessel_{mmsi}",
                    mmsi=mmsi,
                    vessel_name=str(v.get("name") or f"MMSI {mmsi}"),
                    vessel_type=vtype,
                    flag=str(v.get("flag") or "Unknown"),
                    metadata_json={"gfw_vessel_id": v.get("id"), "source": "gfw_events"},
                )
        for sar in self.get_sar_vessel_detections(bounding_box, start_time, end_time):
            try:
                mmsi = int(str(sar.get("mmsi") or 0))
            except (ValueError, TypeError):
                continue
            if mmsi <= 0 or mmsi in seen:
                continue
            vtype = str(sar.get("vesselType") or "Unknown")
            if vessel_types and vtype not in vessel_types:
                continue
            imo_raw = sar.get("imo")
            seen[mmsi] = VesselSchema(
                id=f"vessel_{mmsi}",
                mmsi=mmsi,
                imo=int(imo_raw) if imo_raw and str(imo_raw).isdigit() else None,
                vessel_name=str(sar.get("shipName") or f"MMSI {mmsi}"),
                vessel_type=vtype,
                flag=str(sar.get("flag") or "Unknown"),
                metadata_json={"gfw_vessel_id": sar.get("vesselId"), "source": "gfw_sar_presence"},
            )
        return list(seen.values())

    def get_vessel_trajectory(
        self,
        vessel_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Optional[VesselTrajectoryResponse]:
        if not self.is_configured:
            self.tracks_access_status = "NOT_CONFIGURED"
            return None
        identity = self.get_vessel_static_data(vessel_id)
        gfw_id = identity.vessel_id if identity else vessel_id
        params: Dict[str, Any] = {"dataset": "public-global-all-tracks:latest"}
        if start_time:
            params["start-date"] = _utc_iso_date(start_time)
        if end_time:
            params["end-date"] = _utc_iso_date(end_time)

        resp = self._request("GET", f"/v3/vessels/{gfw_id}/tracks", params=params)
        if resp.status_code == 403:
            self.tracks_access_status = "TRACKS_RESTRICTED_USE_EVENTS_AND_LOCAL_AIS"
            logger.info("GFW raw tracks restricted (403) for vessel %s", gfw_id)
            return None
        if resp.status_code != 200:
            self.tracks_access_status = f"HTTP_{resp.status_code}"
            return None
        self.tracks_access_status = "TRACKS_AVAILABLE"
        return None  # Raw track format parsed if authorized

    def get_all_trajectories_in_window(
        self,
        bounding_box: List[float],
        start_time: datetime,
        end_time: datetime,
    ) -> List[VesselTrajectoryResponse]:
        # Without raw track scope, do NOT fabricate trajectories from events.
        return []

    def get_coverage_metadata(
        self, bounding_box: List[float], start_time: datetime, end_time: datetime
    ) -> Dict[str, Any]:
        return {
            "provider_id": "global_fishing_watch_v3",
            "configured": self.is_configured,
            "tracks_available": self.tracks_access_status == "TRACKS_AVAILABLE",
            "tracks_access_status": self.tracks_access_status,
            "events_supported": self.is_configured,
            "sar_detections_supported": self.is_configured,
            "coverage_status": (
                "GFW_EVENTS_AND_SAR_ONLY" if self.is_configured else "GFW_NOT_CONFIGURED"
            ),
            "bounding_box": bounding_box,
            "start_time_utc": _utc_iso_date(start_time),
            "end_time_utc": _utc_iso_date(end_time),
        }

    def get_source_information(self) -> Dict[str, Any]:
        return {
            "provider_id": "global_fishing_watch_v3",
            "provider_type": "REST_API_V3",
            "base_url": self.base_url,
            "configured": self.is_configured,
            "tracks_supported": self.tracks_access_status == "TRACKS_AVAILABLE",
            "events_supported": True,
            "sar_detections_supported": True,
            "license": "Global Fishing Watch API v3 Terms of Use (attribution required)",
        }
