"""Wind-only and current-only NetCDF files must not become calm forcing."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from app.services.environmental.netcdf_provider import NetCDFEnvironmentalProvider


def _write(path: Path, variables: dict) -> None:
    data = {
        name: (("time", "latitude", "longitude"), np.full((1, 2, 2), value, dtype=np.float32))
        for name, value in variables.items()
    }
    ds = xr.Dataset(
        data,
        coords={
            "time": [np.datetime64("2019-09-08T12:00:00")],
            "latitude": [31.0, 31.25],
            "longitude": [-81.5, -81.25],
        },
    )
    ds.to_netcdf(path)


def test_wind_only_netcdf_is_rejected(tmp_path: Path):
    path = tmp_path / "wind.nc"
    _write(path, {"u10": 1.5, "v10": -0.4})
    provider = NetCDFEnvironmentalProvider(path)
    with pytest.raises(ValueError, match="current"):
        provider.get_conditions(31.1, -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc))


def test_current_only_netcdf_is_rejected(tmp_path: Path):
    path = tmp_path / "current.nc"
    _write(path, {"uo": 0.1, "vo": 0.2})
    provider = NetCDFEnvironmentalProvider(path)
    with pytest.raises(ValueError, match="wind"):
        provider.get_conditions(31.1, -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc))


def test_complete_pair_is_read(tmp_path: Path):
    path = tmp_path / "both.nc"
    _write(path, {"u10": 1.5, "v10": -0.4, "uo": 0.1, "vo": 0.2})
    snap = NetCDFEnvironmentalProvider(path).get_conditions(
        31.1, -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc)
    )
    assert snap.wind.u_component_mps == pytest.approx(1.5)
    assert snap.ocean_current.v_component_mps == pytest.approx(0.2)
    assert snap.raw_data["metadata"]["interpolation_method"] == "nearest_with_bounds_check"


@pytest.mark.parametrize("lat,lon,time", [
    (30.0, -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc)),
    (31.1, -82.0, datetime(2019, 9, 8, 12, tzinfo=timezone.utc)),
    (31.1, -81.4, datetime(2019, 9, 8, 13, tzinfo=timezone.utc)),
    (float("nan"), -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc)),
])
def test_outside_coverage_is_rejected(tmp_path, lat, lon, time):
    path = tmp_path / "both.nc"
    _write(path, {"u10": 1, "v10": 2, "uo": 3, "vo": 4})
    with pytest.raises(ValueError):
        NetCDFEnvironmentalProvider(path).get_conditions(lat, lon, time)


def test_nonfinite_forcing_is_rejected(tmp_path):
    path = tmp_path / "infinite.nc"
    _write(path, {"u10": float("inf"), "v10": 2, "uo": 3, "vo": 4})
    with pytest.raises(ValueError, match="Non-finite"):
        NetCDFEnvironmentalProvider(path).get_conditions(31.1, -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc))


def test_descending_latitude_and_positive_longitude_grid(tmp_path):
    path = tmp_path / "wrapped.nc"
    ds = xr.Dataset({name: (("time", "latitude", "longitude"), np.ones((1, 2, 2))) for name in ("u10", "v10", "uo", "vo")}, coords={"time": [np.datetime64("2019-09-08T12:00:00")], "latitude": [31.25, 31.0], "longitude": [278.5, 278.75]})
    ds.to_netcdf(path)
    snap = NetCDFEnvironmentalProvider(path).get_conditions(31.1, -81.4, datetime(2019, 9, 8, 12, tzinfo=timezone.utc))
    assert snap.wind.u_component_mps == 1


def test_missing_time_is_rejected(tmp_path):
    path = tmp_path / "timeless.nc"
    xr.Dataset(coords={"latitude": [31.0], "longitude": [-81.5]}).to_netcdf(path)
    with pytest.raises(ValueError, match="time"):
        NetCDFEnvironmentalProvider(path).get_conditions(31.0, -81.5, datetime(2019, 9, 8, 12, tzinfo=timezone.utc))
