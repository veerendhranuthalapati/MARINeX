"""
Zenodo record access for the Sentinel-1 oil spill dataset
(10.5281/zenodo.8346860, 10.5281/zenodo.8253899, 10.5281/zenodo.13761290).

The image archives are HUGE (23-41 GB). We introspect the 7z archive headers
(via HTTP Range requests) to enumerate members without downloading the archive,
and we subset-extract a deterministic pilot using a seekable range-backed file
object that py7zr reads through. Each image archive is single-class, so the
first K members of each archive give K balanced real samples per class.
"""

from __future__ import annotations

import io
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import requests

try:
    import py7zr
    HAS_PY7ZR = True
except Exception:  # pragma: no cover
    py7zr = None
    HAS_PY7ZR = False

ZENODO_API = "https://zenodo.org/api/records/{record_id}"

# <record_id>: (doi, description tag)
REAL_S1_RECORDS: Dict[str, Dict[str, str]] = {
    "8346860": {"doi": "10.5281/zenodo.8346860", "role": "part_i_oil"},
    "8253899": {"doi": "10.5281/zenodo.8253899", "role": "part_ii_nooil_lookalike"},
    "13761290": {"doi": "10.5281/zenodo.13761290", "role": "part_iii_test_locked"},
}

# Role -> filename predicate. We match by substring so we never assume an exact
# upstream filename, and we never invent a URL (URLs come from the Zenodo API).
S1_ROLE_PATTERNS: Dict[str, str] = {
    "images_oil": "oil_spill_images",
    "masks_oil": "oil_spill_mask",
    "images_no_oil": "no_oil_images",
    "masks_no_oil": "no_oil_mask",
    "images_lookalike": "lookalike_images",
    "masks_lookalike": "lookalike_mask",
    "images_test": "test_images",
}


def select_files(record: ZenodoRecord, role: str) -> List[ZenodoFile]:
    """Return the Zenodo files matching a role (key substring match, caseless)."""
    pat = S1_ROLE_PATTERNS.get(role)
    if pat is None:
        raise KeyError("unknown role: %r (known: %s)" % (role, sorted(S1_ROLE_PATTERNS)))
    pat = pat.casefold()
    return [f for f in record.files if pat in f.key.casefold()]

CHUNK = 4 * 1024 * 1024  # range read block size (bytes)


@dataclass
class ZenodoFile:
    key: str
    size: int
    md5: str
    download_url: str


@dataclass
class ZenodoRecord:
    record_id: str
    doi: str
    title: str
    publication_date: str
    description: str
    files: List[ZenodoFile] = field(default_factory=list)

    def file(self, key: str) -> ZenodoFile:
        for f in self.files:
            if f.key == key:
                return f
        raise KeyError(key)


def fetch_record(record_id: str) -> ZenodoRecord:
    r = requests.get("https://zenodo.org/api/records/%s" % record_id,
                     headers={"Accept": "application/json"}, timeout=120)
    r.raise_for_status()
    rec = r.json()
    files = []
    for f in rec.get("files", []):
        links = f.get("links", {}) or {}
        url = links.get("self") or links.get("content") or (
            "https://zenodo.org/api/records/%s/files/%s/content"
            % (record_id, f["key"])
        )
        files.append(ZenodoFile(key=f["key"], size=int(f.get("size", 0)),
                                md5=(f.get("checksum") or "").replace("md5:", ""),
                                download_url=url))
    return ZenodoRecord(
        record_id=record_id,
        doi=rec.get("metadata", {}).get("doi", ""),
        title=rec.get("metadata", {}).get("title", ""),
        publication_date=rec.get("metadata", {}).get("publication_date", ""),
        description=rec.get("metadata", {}).get("description", ""),
        files=files,
    )


class RangeReadFile(io.RawIOBase):
    """
    Seekable, readable file object backed by HTTP Range requests.
    Fetching is lazy and block-cached; used so py7zr can parse a remote 7z
    archive and extract only the members that are actually needed.
    """

    def __init__(self, url: str, size: int, chunk: int = CHUNK,
                 session: Optional[requests.Session] = None):
        self.url = url
        self.size = size
        self.chunk = chunk
        self.pos = 0
        self._cache: Dict[int, bytes] = {}
        self.transferred = 0
        self.requests = 0
        self._session = session or requests.Session()

    # -- io helpers -------------------------------------------------------
    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET) -> int:  # noqa: D102
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    # -- fetching ---------------------------------------------------------
    def _get(self, url, **kwargs) -> requests.Response:
        last = None
        for attempt in range(6):
            try:
                resp = self._session.get(url, timeout=60, **kwargs)
                if resp.status_code in (200, 206):
                    return resp
                last = "http%s" % resp.status_code
            except Exception as exc:  # noqa: BLE001
                last = repr(exc)
            time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("range GET failed: %s" % last)

    def _fetch(self, start: int, end: int) -> bytes:
        end = min(end, self.size)
        if start >= end:
            return b""
        block = start // self.chunk
        if block not in self._cache:
            bs = block * self.chunk
            be = min(bs + self.chunk, self.size)
            resp = self._get(self.url, headers={"Range": "bytes=%d-%d" % (bs, be - 1)})
            self._cache[block] = resp.content
            self.transferred += len(resp.content)
            self.requests += 1
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[block][start - block * self.chunk: end - block * self.chunk]

    def read(self, n=-1) -> bytes:  # noqa: A003
        if n is None or n < 0:
            n = self.size - self.pos
        n = int(min(n, self.size - self.pos))
        if n <= 0:
            return b""
        out, remaining, pos = [], n, self.pos
        while remaining > 0:
            chunk = self._fetch(pos, pos + remaining)
            if not chunk:
                break
            out.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        self.pos = pos
        return b"".join(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def remote_members(file_url: str, size: int) -> List[str]:
    """Enumerate 7z member names for a remote archive via range requests."""
    if not HAS_PY7ZR:
        raise RuntimeError("py7zr is required")
    rf = RangeReadFile(file_url, size)
    with py7zr.SevenZipFile(rf) as arc:  # type: ignore[union-attr]
        names = list(arc.getnames())
    return names


def extract_subset(file_url: str, size: int, targets: List[str], out_dir: Path,
                   progress: bool = True) -> "ExtractStats":
    """
    Extract a subset of members from a remote solid 7z archive.
    Returns byte-transfer and request statistics for provenance.
    """
    if not HAS_PY7ZR:
        raise RuntimeError("py7zr is required")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rf = RangeReadFile(file_url, size)
    with py7zr.SevenZipFile(rf) as arc:  # type: ignore[union-attr]
        arc.extract(path=str(out_dir), targets=list(targets))
    stats = ExtractStats(
        transferred_bytes=rf.transferred,
        range_requests=rf.requests,
        members=len(targets),
    )
    return stats


def header_magic(url: str) -> dict:
    """Minimal 7z start-header introspection (used for provenance / tests)."""
    r = requests.get(url, headers={"Range": "bytes=0-35"}, timeout=60)
    r.raise_for_status()
    b = r.content
    magic_ok = b[0:6] == b"7z\xbc\xaf\x27\x1c"
    nho, nhs = struct.unpack("<QQ", b[12:20] + b[20:28]) if len(b) >= 28 else (None, None)
    return {"magic_ok": magic_ok, "next_header_offset": nho, "next_header_size": nhs}


@dataclass
class ExtractStats:
    transferred_bytes: int
    range_requests: int
    members: int

    def to_dict(self) -> dict:
        return {
            "transferred_bytes": self.transferred_bytes,
            "transferred_mib": round(self.transferred_bytes / (1024 * 1024), 3),
            "range_requests": self.range_requests,
            "members": self.members,
        }


def head_size(url: str) -> int:
    return int(requests.head(url, timeout=120).headers["Content-Length"])


def download(url: str, dest: Path, chunk: int = 8 * 1024 * 1024) -> int:
    """Plain (non-range) resumable download for small archives (masks)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    resume = tmp.stat().st_size if tmp.exists() else 0
    total = 0
    resp = requests.get(url, headers={"Range": "bytes=%d-" % resume}, stream=True,
                        timeout=120)
    resp.raise_for_status()
    with open(tmp, "ab") as fh:
        for chunk_ in resp.iter_content(chunk_size=chunk):
            if chunk_:
                fh.write(chunk_)
                total += len(chunk_)
    tmp.replace(dest)
    return total


def md5_file(path: Path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()