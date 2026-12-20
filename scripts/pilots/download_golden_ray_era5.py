"""
Download the Golden Ray ERA5 10 m wind subset.

The CDS token is read from application settings and is not printed.
This file is wind only. It must not be passed to NetCDFEnvironmentalProvider
as a complete forcing file, because a missing current pair is filled with 0.0.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from app.core.config import settings  # noqa: E402

DATA_ROOT = Path(r"C:\Users\veere\marinex_data\pilots\global_pilot_001")
TARGET = DATA_ROOT / "raw" / "wind" / "era5_u10_v10_20190906_20190909.nc"
DATASET = "reanalysis-era5-single-levels"
REQUEST = {
    "product_type": ["reanalysis"],
    "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
    "year": ["2019"],
    "month": ["09"],
    "day": ["06", "07", "08", "09"],
    "time": [f"{hour:02d}:00" for hour in range(24)],
    # North, West, South, East
    "area": [33, -84, 28, -78],
    "data_format": "netcdf",
    "download_format": "unarchived",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_cdsapirc() -> None:
    path = Path.home() / ".cdsapirc"
    path.write_text(
        f"url: {settings.CDS_API_URL.strip()}\nkey: {settings.CDS_API_KEY.strip()}\n",
        encoding="utf-8",
    )


def _validate(path: Path) -> dict:
    import xarray as xr

    ds = xr.open_dataset(path)
    try:
        names = list(ds.data_vars)
        time_name = next((name for name in ("time", "valid_time") if name in ds.coords), None)
        lat_name = next((name for name in ("latitude", "lat") if name in ds.coords), None)
        lon_name = next((name for name in ("longitude", "lon") if name in ds.coords), None)
        units = {name: str(ds[name].attrs.get("units", "")) for name in names}
        report = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "dataset": DATASET,
            "variables": names,
            "units": units,
            "latitude": [float(ds[lat_name].min()), float(ds[lat_name].max())] if lat_name else None,
            "longitude": [float(ds[lon_name].min()), float(ds[lon_name].max())] if lon_name else None,
            "time_start": str(ds[time_name].values[0]) if time_name is not None else None,
            "time_end": str(ds[time_name].values[-1]) if time_name is not None else None,
            "time_count": int(ds[time_name].size) if time_name is not None else 0,
            "currents_present": False,
            "do_not_pass_alone_to_netcdf_provider": True,
            "reason": "Wind-only file. NetCDFEnvironmentalProvider would fill missing currents with 0.0.",
        }
    finally:
        ds.close()
    return report


def main() -> None:
    if not settings.CDS_API_KEY.strip() or not settings.CDS_API_URL.strip():
        raise SystemExit("CDS_CREDENTIALS_ABSENT")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file() and TARGET.stat().st_size > 10_000:
        print(f"ALREADY_PRESENT bytes={TARGET.stat().st_size}")
    else:
        _write_cdsapirc()
        import cdsapi

        client = cdsapi.Client(quiet=True)
        client.retrieve(DATASET, REQUEST, str(TARGET))
    if not TARGET.is_file() or TARGET.stat().st_size < 1000:
        raise SystemExit("DOWNLOAD_FAILED empty_file")
    report = _validate(TARGET)
    out = DATA_ROOT / "validation" / "environment_validation.json"
    out.write_text(
        json.dumps(
            {"wind": report, "currents": {"status": "BLOCKED_NO_COPERNICUS_MARINE_LOGIN"}},
            indent=2,
        ),
        encoding="utf-8",
    )
    checksum_path = DATA_ROOT / "manifests" / "file_checksums.sha256"
    line = f"{report['sha256']}  {TARGET}\n"
    previous = checksum_path.read_text(encoding="utf-8") if checksum_path.exists() else ""
    if report["sha256"] not in previous:
        checksum_path.write_text(previous + line, encoding="utf-8")
    print(
        json.dumps(
            {
                "bytes": report["bytes"],
                "variables": report["variables"],
                "units": report["units"],
                "time_count": report["time_count"],
                "time_start": report["time_start"],
                "time_end": report["time_end"],
                "sha256": report["sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
