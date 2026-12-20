"""
Download one Sentinel-1 GRD for the Golden Ray pilot into the pilot data root.

Credentials are read by the existing Earthdata settings loader and are not printed.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from app.core.config import settings  # noqa: E402
from app.services.external_data.earthdata_auth import auth_configured  # noqa: E402

PRODUCT_ID = "S1A_IW_GRDH_1SDV_20190908T112519_20190908T112544_028929_0347A9_4E9A"
DEST = Path(r"C:\Users\veere\marinex_data\pilots\global_pilot_001\raw\sentinel1")


def _redact(message: str) -> str:
    redacted = message
    for secret in (settings.EARTHDATA_PASSWORD, settings.EARTHDATA_USERNAME, settings.EARTHDATA_TOKEN):
        if secret:
            redacted = redacted.replace(secret, "***")
    return redacted[:400]


def main() -> None:
    if not auth_configured():
        raise SystemExit("EARTHDATA_CREDENTIALS_ABSENT")
    DEST.mkdir(parents=True, exist_ok=True)
    existing = list(DEST.glob(f"{PRODUCT_ID}*"))
    complete = [path for path in existing if path.is_file() and path.stat().st_size > 800_000_000]
    if complete:
        print(f"ALREADY_PRESENT {complete[0].name} bytes={complete[0].stat().st_size}")
        return

    import asf_search as asf

    session = asf.ASFSession().auth_with_creds(settings.EARTHDATA_USERNAME, settings.EARTHDATA_PASSWORD)
    results = asf.granule_search([PRODUCT_ID])
    grd = [
        item
        for item in results
        if str(dict(item.properties).get("processingLevel") or "") == "GRD_HD"
        and str(dict(item.properties).get("url") or "").endswith(".zip")
    ]
    if not grd:
        raise SystemExit("GRD_ZIP_NOT_FOUND")
    props = dict(grd[0].properties)
    print(
        f"GRANULE file={props.get('fileName') or props.get('fileID')} "
        f"bytes={props.get('bytes')} start={props.get('startTime')} stop={props.get('stopTime')}"
    )
    filename = str(props.get("fileName") or f"{PRODUCT_ID}.zip")
    expected_bytes = int(props.get("bytes") or 0)
    try:
        grd[0].download(path=str(DEST), session=session)
    except Exception as exc:
        raise SystemExit(f"DOWNLOAD_FAILED {type(exc).__name__} {_redact(str(exc))}") from None
    local = DEST / filename
    if not local.is_file():
        raise SystemExit("DOWNLOAD_FAILED file_missing")
    if expected_bytes and local.stat().st_size != expected_bytes:
        raise SystemExit(f"SIZE_MISMATCH got={local.stat().st_size} expected={expected_bytes}")
    digest = hashlib.sha256()
    with local.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum_path = DEST.parents[1] / "manifests" / "file_checksums.sha256"
    line = f"{digest.hexdigest()}  {local}\n"
    previous = checksum_path.read_text(encoding="utf-8") if checksum_path.exists() else ""
    if digest.hexdigest() not in previous:
        checksum_path.write_text(previous + line, encoding="utf-8")
    print(f"DOWNLOADED bytes={local.stat().st_size} sha256={digest.hexdigest()} path={local.name}")


if __name__ == "__main__":
    main()
