"""
Download PANGAEA DARTIS 2019 JPG/XML assets listed in DARTIS_2019.tab.

Per-file URLs (no account): https://download.pangaea.de/dataset/980773/files/<name>
Bulk ZIP requires PANGAEA login — not used here.

Layout under $MARINEX_DATA_ROOT:
  external/pangaea/dartis_2019/DARTIS_2019.tab
  external/pangaea/dartis_2019/files/<jpg|xml>
  external/pangaea/dartis_2019/download_state.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.external.pangaea_dartis_adapter import (
    FILE_BASE,
    catalog_path,
    default_dartis_root,
    files_dir,
    parse_tab,
)
from ml.data.real import storage


def _download_one(name: str, dest: Path, session) -> dict:
    url = FILE_BASE + name
    if dest.exists() and dest.stat().st_size > 0:
        return {"file": name, "status": "skipped", "bytes": dest.stat().st_size}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    with session.get(url, stream=True, timeout=(30, 300)) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return {"file": name, "status": "ok", "bytes": dest.stat().st_size,
            "seconds": round(time.time() - t0, 2)}


def run(args: argparse.Namespace) -> int:
    import requests

    root = default_dartis_root()
    root.mkdir(parents=True, exist_ok=True)
    tab_dst = catalog_path(root)
    tab_src = Path(args.tab).expanduser().resolve()
    if not tab_src.exists():
        raise SystemExit("tab file not found: %s" % tab_src)
    if not tab_dst.exists() or args.refresh_tab:
        tab_dst.write_bytes(tab_src.read_bytes())
        print("catalog: %s" % tab_dst, flush=True)
    cat = parse_tab(tab_dst)
    names = list(cat.jpg_files) + list(cat.xml_files)
    if args.only == "jpg":
        names = list(cat.jpg_files)
    elif args.only == "xml":
        names = list(cat.xml_files)
    if args.limit:
        names = names[: args.limit]
    state_path = root / "download_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    fd = files_dir(root)
    session = requests.Session()
    session.headers["User-Agent"] = "MARINeX/1.0 (research; DARTIS 980773)"
    failed = []
    done = 0
    for i, name in enumerate(names, 1):
        try:
            rec = _download_one(name, fd / name, session)
            state[name] = rec
            if rec["status"] == "ok":
                done += 1
            if i % 50 == 0 or rec["status"] == "ok":
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                print("[%d/%d] %s %s (%d bytes)" % (i, len(names), name, rec["status"],
                                                   rec.get("bytes", 0)), flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append({"file": name, "error": str(exc)})
            print("FAIL %s: %s" % (name, exc), flush=True)
            if args.fail_fast:
                break
    state_path.write_text(json.dumps({"files": state, "failed": failed}, indent=2),
                          encoding="utf-8")
    print("finished: new=%d failed=%d root=%s" % (done, len(failed), root), flush=True)
    print("data_root=%s" % storage.data_root(), flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tab", default=str(Path.home() / "Downloads" / "DARTIS_2019.tab"),
                    help="source PANGAEA .tab export")
    ap.add_argument("--only", choices=("all", "jpg", "xml"), default="all")
    ap.add_argument("--limit", type=int, default=0, help="pilot: first N files")
    ap.add_argument("--refresh-tab", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())