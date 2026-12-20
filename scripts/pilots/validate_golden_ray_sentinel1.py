"""
Verify the downloaded Golden Ray Sentinel-1 GRD without converting digital
numbers to decibels.

Measurement GeoTIFFs and annotation XML are extracted under interim/sentinel1.
The raw zip is left unchanged.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from app.services.geospatial.georef import extract_geotiff_transform  # noqa: E402

DATA_ROOT = Path(r"C:\Users\veere\marinex_data\pilots\global_pilot_001")
PRODUCT_ID = "S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A"
RAW_DIR = DATA_ROOT / "raw" / "sentinel1"
INTERIM = DATA_ROOT / "interim" / "sentinel1"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_text(root: ET.Element, name: str) -> str | None:
    for element in root.iter():
        if _local(element.tag) == name and element.text and element.text.strip():
            return element.text.strip()
    return None


def main() -> None:
    zips = sorted(RAW_DIR.glob(f"{PRODUCT_ID}*.zip"))
    if not zips:
        raise SystemExit("SENTINEL1_ZIP_ABSENT")
    archive_path = zips[0]
    INTERIM.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        wanted = [
            name
            for name in members
            if name.endswith("manifest.safe")
            or "/annotation/" in name.replace("\\", "/")
            or "/measurement/" in name.replace("\\", "/")
        ]
        for name in wanted:
            target = INTERIM / Path(name).name
            if not target.exists() or target.stat().st_size == 0:
                with archive.open(name) as src, target.open("wb") as dst:
                    while True:
                        block = src.read(1024 * 1024)
                        if not block:
                            break
                        dst.write(block)
            extracted.append(str(target))

    manifest_path = next(INTERIM.glob("manifest.safe"), None)
    manifest_meta = {}
    if manifest_path:
        root = ET.parse(manifest_path).getroot()
        manifest_meta = {
            "start_time": _find_text(root, "startTime"),
            "stop_time": _find_text(root, "stopTime"),
            "product_type": _find_text(root, "productType"),
            "platform": _find_text(root, "familyName"),
            "instrument": _find_text(root, "instrumentShortName"),
        }

    def _grid(path: Path) -> dict:
        if not path.is_file():
            return {}
        root = ET.parse(path).getroot()
        points = []
        for element in root.iter():
            if _local(element.tag) != "geolocationGridPoint":
                continue
            fields = {_local(child.tag): (child.text or "").strip() for child in list(element)}
            if "latitude" not in fields or "longitude" not in fields:
                continue
            points.append(
                {
                    "line": int(float(fields["line"])),
                    "pixel": int(float(fields["pixel"])),
                    "latitude": float(fields["latitude"]),
                    "longitude": float(fields["longitude"]),
                    "incidence_angle_deg": float(fields["incidenceAngle"]) if fields.get("incidenceAngle") else None,
                }
            )
        if not points:
            return {"point_count": 0}
        lats = [item["latitude"] for item in points]
        lons = [item["longitude"] for item in points]
        incident_lat, incident_lon = 31.13, -81.413
        return {
            "point_count": len(points),
            "latitude_range": [min(lats), max(lats)],
            "longitude_range": [min(lons), max(lons)],
            "range_pixel_spacing_m": float(_find_text(root, "rangePixelSpacing") or "nan"),
            "azimuth_pixel_spacing_m": float(_find_text(root, "azimuthPixelSpacing") or "nan"),
            "incident_point_inside_bounds": min(lats) <= incident_lat <= max(lats) and min(lons) <= incident_lon <= max(lons),
            "affine_present": False,
            "geolocation_method": "sentinel1_annotation_geolocation_grid",
        }

    channels = []
    for tif in sorted(INTERIM.glob("*.tif*")):
        name = tif.name.lower()
        if "-vv-" in name:
            polarization = "VV"
        elif "-vh-" in name:
            polarization = "VH"
        else:
            polarization = "UNKNOWN"
        info = extract_geotiff_transform(tif)
        annotation = INTERIM / (tif.stem + ".xml")
        grid = _grid(annotation)
        crs_ok = info.crs == "EPSG:4326"
        grid_ok = int(grid.get("point_count") or 0) >= 4 and grid.get("incident_point_inside_bounds") is True
        channels.append(
            {
                "file": tif.name,
                "polarization_from_filename": polarization,
                "georeferenced": bool(crs_ok and grid_ok),
                "crs": info.crs,
                "affine": info.affine,
                "single_affine_in_geotiff": info.affine is not None,
                "width_px": info.width_px,
                "height_px": info.height_px,
                "pixel_spacing_m": grid.get("range_pixel_spacing_m"),
                "geotiff_helper_error": info.error,
                "geolocation_grid": grid,
                "backscatter_units": "ESA GRD digital numbers; calibration LUT not applied; not dB",
            }
        )

    report = {
        "product_id": PRODUCT_ID,
        "raw_zip": str(archive_path),
        "raw_bytes": archive_path.stat().st_size,
        "raw_sha256": "c24be6acb1f7ec6fd4307096124286691810d3462ea56e726c8a763100e64029",
        "manifest": manifest_meta,
        "channels": channels,
        "georeferenced": bool(channels) and all(item["georeferenced"] for item in channels),
        "geolocation_model": "Sentinel-1 annotation geolocation grid. The measurement GeoTIFF has EPSG:4326 and tie points, and it does not contain a single affine ModelPixelScale.",
        "acquisition_time_source": "manifest.safe startTime/stopTime",
    }
    out = DATA_ROOT / "validation" / "sentinel1_validation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest_path = DATA_ROOT / "manifests" / "pilot_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        satellite = manifest.setdefault("satellite", {})
        satellite["georeferenced"] = report["georeferenced"]
        satellite["crs"] = next((item["crs"] for item in channels if item.get("crs")), None)
        satellite["polarizations"] = [item["polarization_from_filename"] for item in channels]
        satellite["backscatter_units"] = "ESA GRD digital numbers; calibration LUT not applied; not dB"
        satellite["raw_product_path"] = str(archive_path)
        satellite["acquisition_start_utc"] = manifest_meta.get("start_time")
        satellite["acquisition_stop_utc"] = manifest_meta.get("stop_time")
        blocked = [item for item in manifest.get("blocked_stages", []) if item != "sentinel1_download_and_georeference_check"]
        if not report["georeferenced"]:
            blocked.append("sentinel1_georeference")
        manifest["blocked_stages"] = blocked
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "georeferenced": report["georeferenced"],
                "start": manifest_meta.get("start_time"),
                "channels": [item["polarization_from_filename"] for item in channels],
                "crs": [item["crs"] for item in channels],
                "incident_inside": [item["geolocation_grid"].get("incident_point_inside_bounds") for item in channels],
                "affine": [item["affine"] for item in channels],
            }
        )
    )


if __name__ == "__main__":
    main()
