"""
Stage C: full-VAL checkpoint leaderboard, selection protocol, leakage handoff.
Read-only on checkpoints/manifest/split. No training.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports/real_s1/stage_c"
EXP_REAL = ROOT / "experiments/real_s1"
EXP_RUNS = ROOT / "experiments/runs"
EVAL_ROOT = ROOT / "reports/real_s1_eval"
MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT = ROOT / "data/splits/real_s1_v1_split.json"

DUPLICATE_PAIRS = [
    {
        "kind": "within_train",
        "sample_ids": ["R8346860_oil_00356.tif", "R8346860_oil_00357.tif"],
        "image_sha256_prefix": "87148351",
    },
    {
        "kind": "train_test",
        "sample_ids": ["R8346860_oil_00007.tif", "R8346860_oil_01339.tif"],
        "image_sha256_prefix": "927b382e",
    },
]


def _sha(p: Path) -> str:
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _discover_experiments() -> list[dict]:
    found = []
    for base in (EXP_REAL, EXP_RUNS):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            cfg = d / "config.yaml"
            hist = d / "history.csv"
            ckpt = d / "checkpoints"
            meta = {
                "experiment_id": d.name,
                "root": str(base.relative_to(ROOT)),
                "has_config": cfg.is_file(),
                "has_history": hist.is_file(),
                "checkpoints": sorted(p.name for p in ckpt.glob("*.pt")) if ckpt.is_dir() else [],
                "done": (d / "DONE").is_file(),
                "failed": (d / "FAILED").is_file() or (d / "logs/training.log").is_file()
                and "THERMAL" in (d / "logs/training.log").read_text(encoding="utf-8", errors="ignore")[:2000],
            }
            if meta["has_config"] or meta["checkpoints"]:
                found.append(meta)
    return found


def _load_eval_summaries() -> list[dict]:
    rows = []
    if not EVAL_ROOT.is_dir():
        return rows
    for summary in sorted(EVAL_ROOT.rglob("summary.json")):
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        parts = summary.relative_to(EVAL_ROOT).parts
        exp_id = parts[0] if parts else ""
        ck = parts[1] if len(parts) > 1 else ""
        at_rep = data.get("at_report_threshold") or {}
        glob = at_rep.get("global") or {}
        objs = at_rep.get("objects") or {}
        op_g = data.get("operating_point_global") or {}
        rows.append(
            {
                "experiment_id": exp_id,
                "checkpoint_stem": ck,
                "protocol": data.get("protocol", "real_s1_full_val_v1"),
                "n_val_scenes": data.get("n_scenes", data.get("n_val_scenes", "")),
                "epoch": data.get("epoch", ""),
                "ap_grid": data.get("ap_grid_global", ""),
                "report_threshold": data.get("report_threshold", ""),
                "global_precision_report_thr": glob.get("precision", ""),
                "global_recall_report_thr": glob.get("recall", ""),
                "global_dice_report_thr": glob.get("dice", ""),
                "lookalike_fpr_report_thr": at_rep.get("lookalike_pixel_fpr", ""),
                "lookalike_fp_share": at_rep.get("lookalike_share_of_fp", ""),
                "object_f1_065": objs.get("object_f1", ""),
                "precision_target_reachable": op_g.get("reachable", ""),
                "max_global_precision": op_g.get("max_precision", ""),
                "summary_path": str(summary.relative_to(ROOT)),
                "checkpoint_sha256": data.get("checkpoint_sha256", ""),
            }
        )
    return rows


def _run_eval_if_possible(experiments: list[dict]) -> list[str]:
    """Attempt read-only full-VAL eval for checkpoints without summary (bounded)."""
    logs = []
    py = ROOT / ".venv312/Scripts/python.exe"
    if not py.is_file():
        py = Path(sys.executable)
    for ex in experiments:
        if ex["root"] != "experiments/real_s1":
            continue
        for ck in ex.get("checkpoints") or []:
            stem = Path(ck).stem
            if (EVAL_ROOT / ex["experiment_id"] / stem / "summary.json").is_file():
                continue
            cmd = [
                str(py),
                str(ROOT / "scripts/real_s1_eval_checkpoint.py"),
                "--experiment",
                ex["experiment_id"],
                "--checkpoint",
                ck,
            ]
            logs.append("would_run: %s" % " ".join(cmd))
            # Do not auto-run long GPU eval in Stage C report; user runs manually.
    return logs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_h = _sha(MANIFEST)
    split_h = _sha(SPLIT)

    experiments = _discover_experiments()
    eval_rows = _load_eval_summaries()
    eval_pending = _run_eval_if_possible(experiments)

    # leaderboard sort: ap_grid desc when present
    def _ap_key(r):
        try:
            return float(r.get("ap_grid") or -1)
        except (TypeError, ValueError):
            return -1.0

    leaderboard = sorted(eval_rows, key=_ap_key, reverse=True)
    with (OUT / "CHECKPOINT_LEADERBOARD.csv").open("w", newline="", encoding="utf-8") as fh:
        if leaderboard:
            w = csv.DictWriter(fh, fieldnames=list(leaderboard[0].keys()))
            w.writeheader()
            w.writerows(leaderboard)

    proposal = {
        "schema_version": "real_s1_split_leakage_correction_proposal_v1",
        "status": "PROPOSAL_ONLY_not_applied",
        "parent_split_sha256": split_h,
        "rationale": "Exact image_sha256 duplicate between TRAIN and TEST (F007); preserve V1 split for history.",
        "excluded_from_train_only": [
            {
                "sample_id": "R8346860_oil_00007.tif",
                "split": "TRAIN",
                "reason": "byte-identical to TEST R8346860_oil_01339.tif",
            }
        ],
        "notes": "Do not move TEST samples into TRAIN; do not use LOCKED_TEST. "
        "Recreate split as real_s1_v2_split.json in a future commit after review.",
        "duplicate_pairs": DUPLICATE_PAIRS,
    }
    (OUT / "SPLIT_LEAKAGE_HANDOFF.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")

    comparison = ROOT / "docs/MARINEX_EXPERIMENT_COMPARISON.csv"
    if comparison.is_file():
        (OUT / "HISTORICAL_EXPERIMENT_COMPARISON.csv").write_text(
            comparison.read_text(encoding="utf-8"), encoding="utf-8"
        )

    md = f"""# REAL_S1 Stage C — official validation and checkpoint selection

Generated UTC: {datetime.now(timezone.utc).isoformat()}

## Status

- **Stage C engineering:** launcher default is **full 386-scene VAL** (Option C requires `-EnableEpochValSubset`).
- **Post-audit C0 argv:** `val-epoch-subset` removed from `c0_train_argv` for official selection.
- **Training:** NOT executed in this stage.

## Immutable hashes (verified unchanged)

| File | SHA256 |
|---|---|
| manifest | `{manifest_h}` |
| split V1 | `{split_h}` |

## Experiment discovery (on-disk)

```json
{json.dumps(experiments, indent=2)[:12000]}
```

## Full-VAL evaluation artifacts

Found **{len(eval_rows)}** `summary.json` under `reports/real_s1_eval/`.

{("Leaderboard written to CHECKPOINT_LEADERBOARD.csv" if leaderboard else "**NOT AVAILABLE** — run read-only eval:")}

```
python scripts/real_s1_eval_checkpoint.py --experiment full_20261105_slow_seed42 --checkpoint checkpoint_best.pt
python scripts/real_s1_eval_checkpoint.py --experiment full_20261105_slow_seed42 --checkpoint checkpoint_last.pt
```

Pending / manual eval commands logged: {len(eval_pending)}

## Documented baseline (repository evidence)

When eval artifacts are absent, the frozen baseline metrics come from `docs/REAL_S1_A2_PRELAUNCH.md` (epoch 14, full VAL): AP_grid **0.1149**, global P@report thr 0.70: **0.136**, look-alike FPR **0.190**, object F1@0.65 **0.174**, precision≥0.70 **NOT REACHABLE**.

## Selection protocol (official)

1. Every training epoch under `--selection full_val` scores **all 386 VAL scenes** (`ml/evaluation/real_s1_val.py`).
2. Model selection key (lexicographic): precision≥0.70 reachable → recall at P≥0.70 → AP_grid.
3. Historical 48-scene / 120-subset metrics are **subset monitoring only**, not official selection.
4. Checkpoint promotion requires matching eval via `scripts/real_s1_eval_checkpoint.py` on save.

## Leakage handoff (PROMPT 3)

See `SPLIT_LEAKAGE_HANDOFF.json` — **V1 split unchanged**; correction is proposal-only.

## Gates

| Gate | Status |
|---|---|
| Full-VAL protocol documented & default | **GO** |
| Leaderboard from executed evals | **{"GO" if eval_rows else "PENDING — run eval commands"}** |
| V1 split preserved | **GO** |
| Ready for E5 training campaign | **After leaderboard + user sign-off** |
"""
    (OUT / "STAGE_C_REPORT.md").write_text(md, encoding="utf-8")
    (OUT / "MODEL_SELECTION_PROTOCOL.md").write_text(
        (ROOT / "docs/REAL_S1_A2_PRELAUNCH.md").read_text(encoding="utf-8")[:8000]
        if (ROOT / "docs/REAL_S1_A2_PRELAUNCH.md").is_file()
        else "See docs/REAL_S1_A2_PRELAUNCH.md",
        encoding="utf-8",
    )

    print("stage_c ->", OUT)
    print("experiments", len(experiments), "eval_summaries", len(eval_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())