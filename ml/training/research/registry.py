"""Unified experiment registry for REAL_S1 research (read-only scan)."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[3]
EVAL_ROOT = ROOT / "reports/real_s1_eval"
EXP_ROOTS = (ROOT / "experiments/real_s1", ROOT / "experiments/runs")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_cfg(cfg_p: Path) -> Dict[str, Any]:
    if not cfg_p.is_file():
        return {}
    try:
        return yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}


def build_registry_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for base in EXP_ROOTS:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            cfg = _read_cfg(d / "config.yaml")
            dataset = cfg.get("dataset", "")
            is_real = dataset == "REAL_S1_V1" or base.name == "real_s1"
            ck_dir = d / "checkpoints"
            cks = sorted(ck_dir.glob("*.pt")) if ck_dir.is_dir() else []
            best_summ = EVAL_ROOT / d.name / "checkpoint_best" / "summary.json"
            metrics = {}
            if best_summ.is_file():
                try:
                    metrics = json.loads(best_summ.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    metrics = {}
            base_row = {
                "experiment_id": d.name,
                "track": "REAL_S1" if is_real else "other",
                "dataset_version": dataset or "unknown",
                "hypothesis": cfg.get("research_hypothesis", ""),
                "preprocessing": cfg.get("preprocessing", "P0_default"),
                "architecture": (cfg.get("model") or {}).get("name", ""),
                "seed": cfg.get("seed", ""),
                "optimizer": cfg.get("optimizer", "AdamW"),
                "lr": cfg.get("lr", ""),
                "weight_decay": cfg.get("weight_decay", ""),
                "batch_size": cfg.get("batch_size", ""),
                "grad_accumulation": cfg.get("grad_accumulation", ""),
                "effective_batch_size": cfg.get("effective_batch_size", ""),
                "amp": cfg.get("amp", ""),
                "loss": cfg.get("loss", ""),
                "pos_weight": cfg.get("pos_weight", ""),
                "pos_weight_source": cfg.get("pos_weight_source", ""),
                "crops_per_image": cfg.get("crops_per_image", ""),
                "positive_fraction": cfg.get("positive_fraction", ""),
                "selection": cfg.get("selection", ""),
                "val_protocol": cfg.get("val_protocol", ""),
                "epoch_budget": cfg.get("epochs", ""),
                "outcome": cfg.get("outcome", ""),
                "exploratory": cfg.get("exploratory", ""),
                "ap_grid_full_val": metrics.get("ap_grid_global", ""),
                "lookalike_fpr_report": (metrics.get("at_report_threshold") or {}).get(
                    "lookalike_pixel_fpr", ""
                ),
                "git_commit": (d / "git_commit.txt").read_text(encoding="utf-8").strip()
                if (d / "git_commit.txt").is_file()
                else "",
                "manifest_sha256": cfg.get("manifest_sha256", ""),
                "split_sha256": cfg.get("split_sha256", ""),
                "n_checkpoints": len(cks),
                "checkpoint_best_sha256": _sha256_file(cks[-1]) if cks else "",
                "full_val_eval_present": str(best_summ.is_file()),
                "registry_scanned_utc": datetime.now(timezone.utc).isoformat(),
            }
            if not cks:
                rows.append({**base_row, "checkpoint": "", "status": "no_checkpoint"})
                continue
            for ck in cks:
                rows.append({**base_row, "checkpoint": ck.name, "checkpoint_sha256": _sha256_file(ck)})
    return rows


def write_registry_csv(path: Path) -> None:
    rows = build_registry_rows()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)