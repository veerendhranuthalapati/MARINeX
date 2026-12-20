"""
MarineCadastre broadcast-point field normalization.

Blank identity fields stay blank. AIS "not available" sentinels become null
so they are not stored as real speeds, courses, or headings.
"""

from __future__ import annotations

from typing import Optional


# ITU-R M.1371: SOG 102.3 knots means not available (1022 in tenths of a knot).
SOG_NOT_AVAILABLE_KNOTS = 102.2
# COG 360.0 degrees means not available.
COG_NOT_AVAILABLE_DEG = 360.0
# True heading 511 means not available.
HEADING_NOT_AVAILABLE_DEG = 511.0


def blank_to_none(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def parse_imo(value: object) -> Optional[int]:
    """Return a 7-digit IMO, or None when the message left it blank."""
    text = blank_to_none(value)
    if text is None:
        return None
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        return None
    imo = int(text)
    if not (1_000_000 <= imo <= 9_999_999):
        return None
    return imo


def parse_speed_knots(value: object) -> Optional[float]:
    text = blank_to_none(value)
    if text is None:
        return None
    speed = float(text)
    if speed >= SOG_NOT_AVAILABLE_KNOTS:
        return None
    return speed


def parse_course_deg(value: object) -> Optional[float]:
    text = blank_to_none(value)
    if text is None:
        return None
    course = float(text)
    if course < 0.0 or course >= COG_NOT_AVAILABLE_DEG:
        return None
    return course


def parse_heading_deg(value: object) -> Optional[float]:
    text = blank_to_none(value)
    if text is None:
        return None
    heading = float(text)
    if heading >= HEADING_NOT_AVAILABLE_DEG or heading < 0.0:
        return None
    return heading
