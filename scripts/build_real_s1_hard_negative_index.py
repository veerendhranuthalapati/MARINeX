"""Build the A2 dark-window index from TRAIN look-alike images (CPU only, no model).

    python scripts/build_real_s1_hard_negative_index.py

Writes $MARINEX_DATA_ROOT/processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json
(windows per TRAIN look-alike image + provenance) and a statistics report to
reports/real_s1_a2/hn_index_stats.json. TRAIN oil / no_oil images are scanned
with the same detector for CALIBRATION STATISTICS ONLY (how much real oil the
"dark" criterion covers, how selective it is); they are not added to the index.
VAL / TEST / LOCKED_TEST are never opened.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real import hard_negatives as hn  # noqa: E402
from ml.data.real import storage  # noqa: E402


def _load_trainer():
    spec = importlib.util.spec_from_file_location("real_s1_train", ROOT / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images per class")
    args = ap.parse_args()
    rst = _load_trainer()
    params = dict(hn.DEFAULT_PARAMS)
    rows = rst.available_rows(rst.MANIFEST_CSV)
    split_data = json.loads(rst.SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {sid: name.upper() for name, ids in split_data["splits"].items() for sid in ids}
    train = sorted([r for r in rows if split_map.get(r.sample_id) == "TRAIN"], key=lambda r: r.sample_id)
    assert all(split_map[r.sample_id] == "TRAIN" for r in train)
    by_cls = {k: [r for r in train if r.klass == k] for k in ("lookalike", "oil", "no_oil")}
    if args.limit:
        by_cls = {k: v[: args.limit] for k, v in by_cls.items()}
    out_path = Path(args.out) if args.out else (Path(storage.data_root()) / "processed" / "hard_negatives"
                                                / "real_s1_v1_lookalike_dark_v1.json")
    win, step = int(params["window"]), int(params["step"])
    windows, stats = {}, {k: [] for k in by_cls}
    t0 = time.time()
    n_done = 0
    for klass, rs in by_cls.items():
        for r in rs:
            img, mask = rst._load_pair(r)
            if img is None:
                stats[klass].append({"sample_id": r.sample_id, "error": "load_failed"})
                continue
            dark, contrast = hn.dark_block_map(img, params)
            fr = hn.window_dark_fractions(dark, img.shape[0], img.shape[1], params)
            flagged = [(y, x) for (y, x, f) in fr if f >= params["min_dark_fraction"]]
            rec = {"sample_id": r.sample_id, "n_windows": len(fr), "n_dark_windows": len(flagged),
                   "dark_block_fraction": round(float(dark.mean()), 5)}
            if klass == "lookalike":
                windows[r.sample_id] = [[int(y), int(x)] for (y, x) in flagged]
            if klass == "oil":
                b = int(params["block"])
                gt = mask > 0
                hb, wb = dark.shape
                gt_b = gt[: hb * b, : wb * b].reshape(hb, b, wb, b)
                gt_pix_per_block = gt_b.sum(axis=(1, 3))
                rec["gt_pixels"] = int(gt.sum())
                rec["gt_pixels_in_dark_blocks"] = int(gt_pix_per_block[dark].sum())
                pos_win = {(y, x) for y in range(0, max(1, gt.shape[0] - win + 1), step)
                           for x in range(0, max(1, gt.shape[1] - win + 1), step)
                           if gt[y:y + win, x:x + win].any()}
                fl = set(flagged)
                rec["positive_windows"] = len(pos_win)
                rec["positive_windows_flagged"] = len(pos_win & fl)
                rec["negative_windows"] = len(fr) - len(pos_win)
                rec["negative_windows_flagged"] = len(fl - pos_win)
            stats[klass].append(rec)
            n_done += 1
            if n_done % 100 == 0:
                print("[hn] %d images  %.0fs" % (n_done, time.time() - t0), flush=True)

    def agg(klass):
        s = [x for x in stats[klass] if "error" not in x]
        tot_w = sum(x["n_windows"] for x in s)
        out = {"images": len(stats[klass]), "load_failed": len(stats[klass]) - len(s),
               "images_with_dark_window": sum(1 for x in s if x["n_dark_windows"] > 0),
               "windows": tot_w, "dark_windows": sum(x["n_dark_windows"] for x in s),
               "dark_window_fraction": round(sum(x["n_dark_windows"] for x in s) / max(tot_w, 1), 4),
               "mean_dark_block_fraction": round(float(np.mean([x["dark_block_fraction"] for x in s])), 5)
               if s else None}
        if klass == "oil" and s:
            gp = sum(x["gt_pixels"] for x in s)
            out.update({
                "oil_pixel_coverage_by_dark_blocks": round(sum(x["gt_pixels_in_dark_blocks"] for x in s) / max(gp, 1), 4),
                "positive_windows": sum(x["positive_windows"] for x in s),
                "positive_window_recall": round(sum(x["positive_windows_flagged"] for x in s)
                                                / max(sum(x["positive_windows"] for x in s), 1), 4),
                "oil_image_negative_window_flag_rate": round(sum(x["negative_windows_flagged"] for x in s)
                                                             / max(sum(x["negative_windows"] for x in s), 1), 4)})
        return out

    summary = {k: agg(k) for k in by_cls}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    index = {
        "built_at": datetime.now(timezone.utc).isoformat(), "git_commit": git,
        "built_from_split": "TRAIN", "classes": ["lookalike"],
        "split_file": str(rst.SPLIT_JSON), "split_sha256": rst.sha256_file(rst.SPLIT_JSON),
        "manifest_sha256": rst.sha256_file(rst.MANIFEST_CSV),
        "detector": params, "limit": args.limit or None,
        "summary": summary, "windows": windows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(index), encoding="utf-8")
    tmp.replace(out_path)
    rep = ROOT / "reports" / "real_s1_a2"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "hn_index_stats.json").write_text(json.dumps({"index": str(out_path),
                                                         "index_sha256": hn.sha256_file(out_path),
                                                         "summary": summary, "per_image": stats},
                                                        indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("wrote", out_path, "sha256", hn.sha256_file(out_path), "in %.0fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
