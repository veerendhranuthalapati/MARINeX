"""
Download the Golden Ray surface-current subset from Copernicus Marine.

Credentials are read from the local environment file and are not printed.
This file is currents only. It must not be passed alone to
NetCDFEnvironmentalProvider, because a missing wind pair is filled with 0.0.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

DATA_ROOT = Path(r"C:\Users\veere\marinex_data\pilots\global_pilot_001")
TARGET_DIR = DATA_ROOT / "raw" / "currents"
DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
TARGET_NAME = "cmems_uo_vo_20190906_20190909.nc"


def _load_credentials() -> None:
    env_path = REPO / ".env"
    if not env_path.is_file():
        raise SystemExit("ENV_FILE_ABSENT")
    user = ""
    password = ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key == "COPERNICUS_MARINE_USER":
            user = value
        elif key == "COPERNICUS_MARINE_PASSWORD":
            password = value
    if not user or not password:
        raise SystemExit("CMEMS_CREDENTIALS_ABSENT")
    os.environ["COPERNICUSMARINE_SERVICE_USERNAME"] = user
    os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"] = password


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate(path: Path) -> dict:
    import xarray as xr

    ds = xr.open_dataset(path)
    try:
        names = list(ds.data_vars)
        time_name = next((name for name in ("time", "valid_time") if name in ds.coords or name in ds.dims), None)
        lat_name = next((name for name in ("latitude", "lat") if name in ds.coords or name in ds.dims), None)
        lon_name = next((name for name in ("longitude", "lon") if name in ds.coords or name in ds.dims), None)
        depth_name = next((name for name in ("depth", "elevation") if name in ds.coords or name in ds.dims), None)
        units = {name: str(ds[name].attrs.get("units", "")) for name in names}
        report = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "dataset": DATASET_ID,
            "variables": names,
            "units": units,
            "latitude": [float(ds[lat_name].min()), float(ds[lat_name].max())] if lat_name else None,
            "longitude": [float(ds[lon_name].min()), float(ds[lon_name].max())] if lon_name else None,
            "depth": [float(v) for v in ds[depth_name].values.reshape(-1)] if depth_name else None,
            "time_start": str(ds[time_name].values[0]) if time_name is not None else None,
            "time_end": str(ds[time_name].values[-1]) if time_name is not None else None,
            "time_count": int(ds[time_name].size) if time_name is not None else 0,
            "native_time_resolution": "daily",
            "wind_present": False,
            "do_not_pass_alone_to_netcdf_provider": True,
            "reason": "Current-only file. NetCDFEnvironmentalProvider would fill missing wind with 0.0.",
        }
    finally:
        ds.close()
    return report


def main() -> None:
    _load_credentials()
    import copernicusmarine

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    existing = TARGET_DIR / TARGET_NAME
    if not (existing.is_file() and existing.stat().st_size > 10_000):
        copernicusmarine.subset(
            dataset_id=DATASET_ID,
            variables=["uo", "vo"],
            minimum_longitude=-84.0,
            maximum_longitude=-78.0,
            minimum_latitude=28.0,
            maximum_latitude=33.0,
            start_datetime="2019-09-06T00:00:00",
            end_datetime="2019-09-09T23:59:59",
            minimum_depth=0.0,
            maximum_depth=1.0,
            output_directory=str(TARGET_DIR),
            output_filename=TARGET_NAME,
            overwrite=True,
        )
    path = existing if existing.is_file() else next(TARGET_DIR.glob("*.nc"), None)
    if path is None or not path.is_file() or path.stat().st_size < 1000:
        raise SystemExit("DOWNLOAD_FAILED empty_file")
    report = _validate(path)
    validation_path = DATA_ROOT / "validation" / "environment_validation.json"
    previous = {}
    if validation_path.exists():
        previous = json.loads(validation_path.read_text(encoding="utf-8"))
    previous["currents"] = report
    validation_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
    checksum_path = DATA_ROOT / "manifests" / "file_checksums.sha256"
    line = f"{report['sha256']}  {path}\n"
    checksums = checksum_path.read_text(encoding="utf-8") if checksum_path.exists() else ""
    if report["sha256"] not in checksums:
        checksum_path.write_text(checksums + line, encoding="utf-8")
    print(
        json.dumps(
            {
                "bytes": report["bytes"],
                "variables": report["variables"],
                "units": report["units"],
                "depth": report["depth"],
                "time_count": report["time_count"],
                "time_start": report["time_start"],
                "time_end": report["time_end"],
                "sha256": report["sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
