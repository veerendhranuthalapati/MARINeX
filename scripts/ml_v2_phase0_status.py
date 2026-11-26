"""
Phase 0 — read-only status snapshot (does not stop training or mutate experiments).

Writes: artifacts/ml_v2/PHASE0_STATUS.md and .json under repo + staging copy.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real import storage as v1_storage
from ml.data.v2.staging import ensure_v2_staging_layout


def _python_processes() -> list[dict]:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-WmiObject Win32_Process -Filter \"name='python.exe'\" | "
                "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        data = json.loads(out) if out.strip() else []
        if isinstance(data, dict):
            data = [data]
        rows = []
        for row in data:
            cmd = (row.get("CommandLine") or "").lower()
            if "real_s1_train" in cmd or "marinex" in cmd and "train" in cmd:
                rows.append(
                    {
                        "pid": row.get("ProcessId"),
                        "command": row.get("CommandLine"),
                        "classification": "possible_training",
                    }
                )
        return rows
    except Exception:
        return []


def _gpu_compute_apps() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "NOT AVAILABLE"


def _manifest_stats() -> dict:
    csv_path = ROOT / "data" / "manifests" / "REAL_S1_V1.csv"
    if not csv_path.is_file():
        return {"status": "MISSING", "path": str(csv_path)}
    import csv

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    by_class: dict[str, int] = {}
    downloaded = 0
    for r in rows:
        by_class[r.get("class", "?")] = by_class.get(r.get("class", "?"), 0) + 1
        if str(r.get("downloaded", "")).lower() in ("true", "1", "yes"):
            downloaded += 1
    return {
        "path": str(csv_path),
        "n_rows": len(rows),
        "by_class": by_class,
        "downloaded_pilot_pairs": downloaded,
        "immutable_note": "manifest is spec for full 3020; Part III is LOCKED_TEST in split policy",
    }


def _zenodo_dirs() -> dict:
    raw = v1_storage.data_root() / "raw" / "sentinel1"
    if not raw.is_dir():
        return {"status": "missing_raw_dir"}
    dirs = [p.name for p in raw.iterdir() if p.is_dir()]
    return {"raw_sentinel1": str(raw), "zenodo_record_dirs": sorted(dirs)}


def _checkpoints() -> dict:
    models = ROOT / "models"
    best = models / "best_model" / "marinex_unet_v1.pt"
    prod = models / "production" / "metadata.json"
    exp = ROOT / "experiments"
    exp_exists = exp.is_dir()
    exp_children = []
    if exp_exists:
        exp_children = [p.name for p in exp.iterdir()][:20]
    return {
        "frozen_synthetic_unet": best.is_file(),
        "production_metadata": prod.is_file(),
        "experiments_dir_exists": exp_exists,
        "experiments_top_level": exp_children,
        "a2_note": "see docs/REAL_S1_A2_PRELAUNCH.md — A2 prepared; verify before launch",
    }


def main() -> int:
    ensure_v2_staging_layout()
    out_dir = ROOT / "artifacts" / "ml_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "marinex_data_root": str(v1_storage.data_root()),
        "training_processes": _python_processes(),
        "gpu_compute_apps": _gpu_compute_apps(),
        "real_s1_v1_manifest": _manifest_stats(),
        "zenodo_archives": _zenodo_dirs(),
        "checkpoints": _checkpoints(),
        "globalosd_root_env": Path(
            (os.environ.get("GLOBALOSD_SAR_ROOT") or "NOT_SET")
        ).as_posix(),
        "deep_sar_sos_root_env": Path(
            (os.environ.get("DEEP_SAR_SOS_ROOT") or "NOT_SET")
        ).as_posix(),
        "policy": {
            "training_started": False,
            "v1_mutations": False,
            "locked_test_used_for_fit": False,
        },
    }
    json_path = out_dir / "PHASE0_STATUS.json"
    json_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")

    lines = [
        "# ML V2 — Phase 0 status",
        "",
        f"- generated: {snap['generated_at']}",
        f"- data root: `{snap['marinex_data_root']}`",
        "",
        "## Active training",
        "",
        f"- GPU compute apps: `{snap['gpu_compute_apps']}`",
        f"- Flagged python trainers: {len(snap['training_processes'])}",
    ]
    for p in snap["training_processes"]:
        lines.append(f"  - pid {p.get('pid')}: `{p.get('command', '')[:120]}`")
    if not snap["training_processes"]:
        lines.append("  - (none flagged — only uvicorn/dev tooling expected)")

    m = snap["real_s1_v1_manifest"]
    lines += [
        "",
        "## REAL_S1_V1 (preserved)",
        "",
        f"- manifest rows: **{m.get('n_rows', 'N/A')}**",
        f"- class counts: `{m.get('by_class')}`",
        f"- downloaded pilot pairs on disk: **{m.get('downloaded_pilot_pairs', 'N/A')}**",
        f"- zenodo dirs: `{snap['zenodo_archives']}`",
        "",
        "## Checkpoints / experiments",
        "",
        f"- `{snap['checkpoints']}`",
        "",
        "## External datasets on disk",
        "",
        f"- GLOBALOSD_SAR_ROOT: `{snap['globalosd_root_env']}`",
        f"- DEEP_SAR_SOS_ROOT: `{snap['deep_sar_sos_root_env']}`",
        "",
        "Set env vars and re-run `scripts/ml_v2_multi_dataset_audit.py` when archives are local.",
    ]
    md_path = out_dir / "PHASE0_STATUS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    staging = v1_storage.data_root() / "staging" / "real_s1_v2" / "reports"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "PHASE0_STATUS.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    print(md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
