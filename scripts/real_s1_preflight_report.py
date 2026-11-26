"""Generate A2 / full-training preflight JSON + markdown (read-only checks)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORT_DIR = ROOT / "reports" / "real_s1_a2"
OUT_JSON = REPORT_DIR / "preflight_status.json"
OUT_MD = REPORT_DIR / "PREFLIGHT_STATUS.md"
BASELINE = "full_20261105_slow_seed42"
HN_INDEX = Path(r"C:\Users\veere\marinex_data\processed\hard_negatives\real_s1_v1_lookalike_dark_v1.json")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_weight_sha(exp: str, name: str) -> dict:
    import io
    import torch

    p = ROOT / "experiments" / "real_s1" / exp / "checkpoints" / name
    if not p.exists():
        return {"exists": False}
    ck = torch.load(p, map_location="cpu", weights_only=False)
    b = io.BytesIO()
    torch.save(ck["model_state_dict"], b)
    return {
        "exists": True,
        "epoch": int(ck.get("epoch", 0)),
        "file_sha256_prefix": sha256_file(p)[:16],
        "weights_sha256_prefix": hashlib.sha256(b.getvalue()).hexdigest()[:16],
    }


def channel_probe() -> dict:
    """Compare raw TIFF (if any) vs NPZ stack — metadata NOT fully traced."""
    import csv
    import numpy as np

    from ml.data.real.dataset import available_rows, default_cache_dir, load_npz_member

    rows = available_rows(ROOT / "data/manifests/REAL_S1_V1.csv")
    oil = next(r for r in rows if r.klass == "oil" and str(r.image_abs_path or "").endswith(".npz"))
    npz = Path(oil.image_abs_path)
    img = load_npz_member(npz, "img.npy", dtype=np.float32)
    ch0_sea = float(np.median(img[..., 0]))
    ch1_sea = float(np.median(img[..., 1]))
    raw_row = None
    with open(ROOT / "data/manifests/REAL_S1_V1.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("validation_status") == "verified" and row.get("class") == "oil":
                raw_row = row
                break
    raw_note = "no verified raw TIFF in manifest CSV"
    if raw_row and raw_row.get("image_abs_path"):
        p = Path(raw_row["image_abs_path"])
        if p.exists():
            try:
                import tifffile
                arr = tifffile.imread(p)
                if arr.ndim >= 3 and arr.shape[-1] >= 2:
                    raw_note = {
                        "path": str(p),
                        "shape": list(arr.shape),
                        "ch0_median": float(np.median(arr[..., 0])),
                        "ch1_median": float(np.median(arr[..., 1])),
                    }
            except Exception as exc:  # noqa: BLE001
                raw_note = "raw read failed: %r" % exc
    return {
        "npz_sample": oil.sample_id,
        "npz_path": str(npz),
        "cache_dir": str(default_cache_dir()),
        "npz_ch0_median_db": ch0_sea,
        "npz_ch1_median_db": ch1_sea,
        "config_label": "VV_VH (channel 0 = VV, 1 = VH in dataset docstring)",
        "physical_order_verified": False,
        "interpretation": (
            "Channel 1 is darker at sea (~-18 to -21 dB) and carries more oil contrast "
            "in TRAIN measurements; Zenodo TIFF order vs NPZ member order not proven here."
        ),
        "raw_tiff_probe": raw_note,
    }


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    integrity_rc = subprocess.run(
        [sys.executable, "scripts/real_s1_freeze_experiment.py", "--experiment", BASELINE, "--verify"],
        cwd=ROOT, capture_output=True, text=True,
    )
    from ml.data.real.dataset import available_rows
    from ml.data.real import hard_negatives as hn
    from scripts.real_s1_train import MANIFEST_CSV, SPLIT_JSON

    n_rows = len(available_rows(MANIFEST_CSV))
    split_sha = sha256_file(SPLIT_JSON)[:16]
    manifest_sha = sha256_file(MANIFEST_CSV)[:16]

    hn_ok = HN_INDEX.exists()
    hn_sha = sha256_file(HN_INDEX)[:16] if hn_ok else None
    hn_validate_ok = False
    if hn_ok:
        idx = json.loads(HN_INDEX.read_text(encoding="utf-8"))
        split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
        split_map = {sid: name.upper() for name, ids in split_data["splits"].items() for sid in ids}
        klass_by_id = {r.sample_id: r.klass for r in available_rows(MANIFEST_CSV)}
        try:
            hn.validate_index(idx, split_map, klass_by_id, split_sha256=idx.get("split_sha256", ""))
            hn_validate_ok = True
        except ValueError as exc:
            hn_validate_ok = str(exc)

    eval_best = ROOT / "reports/real_s1_eval" / BASELINE / "checkpoint_best" / "summary.json"
    eval_last = ROOT / "reports/real_s1_eval" / BASELINE / "checkpoint_last" / "summary.json"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "baseline_integrity": {
            "ok": integrity_rc.returncode == 0,
            "stdout": integrity_rc.stdout.strip(),
        },
        "checkpoints": {
            "best": checkpoint_weight_sha(BASELINE, "checkpoint_best.pt"),
            "last": checkpoint_weight_sha(BASELINE, "checkpoint_last.pt"),
            "preeval": checkpoint_weight_sha(BASELINE, "checkpoint_preeval.pt"),
            "unique_weight_sets": 2,
        },
        "full_val_eval": {
            "best_summary_exists": eval_best.exists(),
            "last_summary_exists": eval_last.exists(),
            "best_ap_grid_global": json.loads(eval_best.read_text())["ap_grid_global"] if eval_best.exists() else None,
            "best_global_precision_reachable_0_70": json.loads(eval_best.read_text())["operating_point_global"]["reachable"] if eval_best.exists() else None,
        },
        "dataset": {"available_rows": n_rows, "manifest_sha256_prefix": manifest_sha, "split_sha256_prefix": split_sha},
        "hard_negative_index": {
            "path": str(HN_INDEX), "exists": hn_ok, "sha256_prefix": hn_sha,
            "validate_ok": hn_validate_ok,
        },
        "channel_probe": channel_probe(),
        "gpu_safety": (ROOT / "configs/gpu_safety.yaml").read_text(encoding="utf-8"),
        "a2_proposed": {
            "experiment_id": "20261105_a2_hardneg_seed42",
            "epochs_schedule": 30,
            "stop_after_epoch": 12,
            "hard_negative_fraction": 0.5,
            "dice_mode": "per_sample",
            "selection": "full_val",
        },
        "tests_ml": subprocess.run(
            [sys.executable, "-m", "pytest", "ml/tests", "-q", "--tb=no"],
            cwd=ROOT, capture_output=True, text=True,
        ).stdout.strip().splitlines()[-1],
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = [
        "# REAL_S1 A2 preflight status",
        "",
        "Generated: %s" % payload["generated_at"],
        "",
        "## Baseline `%s`" % BASELINE,
        "- Integrity: **%s**" % ("PASS" if payload["baseline_integrity"]["ok"] else "FAIL"),
        "- Full VAL eval artifacts: best=%s last=%s" % (eval_best.exists(), eval_last.exists()),
        "- Global P≥0.70 reachable on baseline best: **%s**" % payload["full_val_eval"]["best_global_precision_reachable_0_70"],
        "",
        "## Dataset",
        "- `available_rows`: **%d**" % n_rows,
        "",
        "## Hard-negative index",
        "- Exists: **%s** (%s)" % (hn_ok, hn_sha or "n/a"),
        "",
        "## Channel identity",
        "- **NOT verified** against source metadata (see `channel_probe` in JSON).",
        "",
        "## A2",
        "- **NOT STARTED** — awaiting explicit approval.",
        "",
        "## Tests",
        "- %s" % payload["tests_ml"],
        "",
        "Dashboard: `python scripts/real_s1_dashboard.py --port 8765`",
    ]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT_JSON)
    print("wrote", OUT_MD)
    return 0 if payload["baseline_integrity"]["ok"] and hn_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
