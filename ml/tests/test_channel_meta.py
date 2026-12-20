"""Channel-name metadata must match one local raw oil TIFF. No downloads."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import tifffile

from ml.data.real.channel_meta import CHANNEL_NAMES

RAW_OIL = (
    Path.home()
    / "marinex_data"
    / "raw"
    / "sentinel1"
    / "8346860"
    / "images_oil"
    / "Oil"
    / "00000.tif"
)


def _band_names(path: Path) -> dict[int, str]:
    with tifffile.TiffFile(str(path)) as tf:
        tag = tf.pages[0].tags.get(65000)
        assert tag is not None, "TIFF tag 65000 missing"
        xml = tag.value
        if isinstance(xml, bytes):
            xml = xml.decode("utf-8", "replace")
        text = str(xml)
    found = {}
    for match in re.finditer(
        r"<BAND_INDEX>(\d+)</BAND_INDEX>\s*<BAND_DESCRIPTION\s*/>\s*<BAND_NAME>([^<]+)</BAND_NAME>",
        text,
    ):
        found[int(match.group(1))] = match.group(2)
    return found


@pytest.mark.skipif(not RAW_OIL.is_file(), reason="local raw oil TIFF is not on disk")
def test_raw_oil_tiff_band_order_matches_channel_names():
    bands = _band_names(RAW_OIL)
    assert bands.get(0) == "Sigma0_VH_db"
    assert bands.get(1) == "Sigma0_VV_db"
    assert CHANNEL_NAMES == ("VH", "VV")
