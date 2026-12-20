#!/usr/bin/env python3
"""Run the SIH26143 synthetic end-to-end API demo against a running backend."""

from __future__ import annotations

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def post(path: str, body=None):
    data = json.dumps(body or {}).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    seed = post("/api/v1/demo/seed")
    print("seed:", json.dumps(seed, indent=2)[:500])
    complete = post("/api/v1/demo/cases/incident_complete")
    print("incident_complete conclusion:", complete.get("conclusion"))
    print("artifacts:", json.dumps(complete.get("artifacts"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())