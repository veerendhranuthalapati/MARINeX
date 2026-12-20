"""
Pre-E5: checkpoint census, FP decomposition (existing scenes.npz), prereg, preflight.
Optional: --launch-e5 (single training run) after all gates pass.

  python scripts/pre_e5_pipeline.py
  python scripts/pre_e5_pipeline.py --launch-e5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/real_s1/pre_e5"
sys.path.insert(0, str(ROOT))

E0_ID = "full_20261105_slow_seed42"
E5_ID = "e5_posweight26_seed42"
EVAL_ROOT = ROOT / "reports/real_s1_eval"
MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT = ROOT / "data/splits/real_s1_v1_split.json"
BASES = (ROOT / "experiments/real_s1", ROOT / "experiments/runs")
THR_REPORT = 0.7
THR_05 = 0.5


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _thr_index(thresholds: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(thresholds - t)))


def census() -> Tuple[List[dict], List[dict]]:
    rows: List[dict] = []
    for base in BASES:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            cfg_p = d / "config.yaml"
            cfg: Dict[str, Any] = {}
            if cfg_p.is_file():
                try:
                    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
                except yaml.YAMLError:
                    cfg = {}
            dataset = cfg.get("dataset", "")
            is_real = dataset == "REAL_S1_V1" or base.name == "real_s1"
            ck_dir = d / "checkpoints"
            cks = sorted(ck_dir.glob("*.pt")) if ck_dir.is_dir() else []
            for ck in cks:
                stem = ck.stem
                summ = EVAL_ROOT / d.name / stem / "summary.json"
                rows.append(
                    {
                        "experiment_id": d.name,
                        "track": "REAL_S1" if is_real else "other",
                        "root": str(base.relative_to(ROOT)),
                        "checkpoint": ck.name,
                        "checkpoint_sha256": _sha256(ck),
                        "epoch_in_filename": stem,
                        "seed": cfg.get("seed", ""),
                        "lr": cfg.get("lr", ""),
                        "batch_size": cfg.get("batch_size", ""),
                        "pos_weight": cfg.get("pos_weight", ""),
                        "pos_weight_source": cfg.get("pos_weight_source", ""),
                        "crops_per_image": cfg.get("crops_per_image", ""),
                        "positive_fraction": cfg.get("positive_fraction", ""),
                        "selection": cfg.get("selection", ""),
                        "val_scenes": cfg.get("val_scenes", ""),
                        "val_subset": "subset"
                        if isinstance(cfg.get("val_sample_ids"), list)
                        else cfg.get("val_sample_ids", ""),
                        "hard_negative": json.dumps(cfg.get("hard_negative") or {}),
                        "stage": cfg.get("stage", ""),
                        "architecture": (cfg.get("model") or {}).get("name", ""),
                        "full_val_summary": str(summ.is_file()),
                        "evaluator_compatible": is_real
                        and (cfg.get("model") or {}).get("name", "unet") == "unet",
                    }
                )
            if not cks and cfg:
                rows.append(
                    {
                        "experiment_id": d.name,
                        "track": "REAL_S1" if is_real else "other",
                        "root": str(base.relative_to(ROOT)),
                        "checkpoint": "",
                        "note": "no_checkpoint_files",
                        "seed": cfg.get("seed", ""),
                        "lr": cfg.get("lr", ""),
                        "batch_size": cfg.get("batch_size", ""),
                        "pos_weight": cfg.get("pos_weight", ""),
                    }
                )
    # selective keys for distinct REAL_S1 unet configs
    groups: Dict[str, list] = defaultdict(list)
    for r in rows:
        if r.get("track") != "REAL_S1" or not r.get("evaluator_compatible"):
            continue
        if r.get("stage") == "tiny":
            continue
        key = (
            r.get("lr"),
            r.get("batch_size"),
            r.get("pos_weight"),
            r.get("crops_per_image"),
            r.get("positive_fraction"),
            r.get("val_subset"),
            r.get("hard_negative"),
        )
        groups[key].append(r)
    sel: List[dict] = []
    for key, grp in groups.items():
        rep = grp[0]
        need_eval = [g for g in grp if g.get("full_val_summary") == "False" and g.get("checkpoint")]
        sel.append(
            {
                "config_key": str(key),
                "representative_experiment": rep["experiment_id"],
                "n_checkpoints_in_group": len(grp),
                "needs_full_val_eval": len(need_eval),
                "experiments": ";".join(sorted({g["experiment_id"] for g in grp})),
            }
        )
    return rows, sel


def run_selective_eval(census_rows: List[dict], max_runs: int = 4) -> List[dict]:
    """Read-only eval for compatible checkpoints missing summary (bounded)."""
    py = ROOT / ".venv312/Scripts/python.exe"
    if not py.is_file():
        py = Path(sys.executable)
    log = []
    n = 0
    for r in census_rows:
        if n >= max_runs:
            break
        if r.get("track") != "REAL_S1" or r.get("full_val_summary") != "False":
            continue
        if not r.get("evaluator_compatible") or not r.get("checkpoint"):
            continue
        exp, ck = r["experiment_id"], r["checkpoint"]
        # prioritise completed runs with distinct pos_weight
        if r.get("stage") == "tiny":
            continue
        cmd = [str(py), str(ROOT / "scripts/real_s1_eval_checkpoint.py"),
               "--experiment", exp, "--checkpoint", ck]
        t0 = time.time()
        try:
            rc = subprocess.call(cmd, cwd=ROOT, timeout=3600)
        except subprocess.TimeoutExpired:
            rc = -1
        log.append({"experiment_id": exp, "checkpoint": ck, "exit_code": rc,
                    "seconds": round(time.time() - t0, 1)})
        n += 1
    return log


def fp_decomposition(npz_path: Path) -> Tuple[List[dict], List[dict], str]:
    if not npz_path.is_file():
        return [], [], "missing: %s" % npz_path
    with np.load(npz_path, allow_pickle=False) as z:
        thresholds = np.array(z["thresholds"])
        counts = np.array(z["counts"])
        objects = np.array(z["objects"])
        sample_id = z["sample_id"]
        klass = z["klass"]
        gt_pixels = z["gt_pixels"]
        n_pixels = z["n_pixels"]
        object_thresholds = np.array(z["object_thresholds"])
    ti_rep = _thr_index(thresholds, THR_REPORT)
    ti_05 = _thr_index(thresholds, THR_05)
    oi = int(np.argmin(np.abs(object_thresholds - 0.65)))

    scene_rows = []
    for i in range(len(sample_id)):
        tp, fp, fn, tn = counts[i, ti_rep]
        fp_pct = 100.0 * fp / max(1, n_pixels[i])
        obj = objects[i, oi]
        gt_obj, det, pred_obj, matched, _ = obj
        scene_rows.append(
            {
                "sample_id": str(sample_id[i]),
                "klass": str(klass[i]),
                "gt_positive_pixels": int(gt_pixels[i]),
                "fp_pixels_at_0.7": int(fp),
                "fp_area_percent_at_0.7": round(fp_pct, 6),
                "fn_pixels_at_0.7": int(fn),
                "tp_pixels_at_0.7": int(tp),
                "pred_objects_at_0.65": int(pred_obj),
                "gt_objects_at_0.65": int(gt_obj),
                "matched_objects_at_0.65": int(matched),
                "fp_pixels_at_0.5": int(counts[i, ti_05, 1]),
            }
        )
    region_rows = [{
        "status": "NOT_AVAILABLE",
        "reason": "scenes.npz stores per-scene threshold counts only; no probability rasters or connected-component geometry",
        "artifact": str(npz_path.relative_to(ROOT)),
    }]
    la = [r for r in scene_rows if r["klass"] == "lookalike"]
    la_fp = sorted(la, key=lambda x: -x["fp_pixels_at_0.7"])
    top10_share = sum(r["fp_pixels_at_0.7"] for r in la_fp[:10]) / max(
        1, sum(r["fp_pixels_at_0.7"] for r in la)
    )
    n_la_flag = sum(1 for r in la if r["fp_pixels_at_0.7"] > 0)
    md = f"""# FP concentration (E0 baseline eval artifact)

Source: `{npz_path.relative_to(ROOT)}` at threshold ~{THR_REPORT}.

## Region-level

**NOT AVAILABLE** — evaluator does not persist pixel masks (`ml/evaluation/real_s1_val.py`).

## Scene-level (look-alike)

- Look-alike scenes with any FP @0.7: **{n_la_flag} / {len(la)}**
- Share of look-alike FP pixels in top 10 scenes: **{top10_share:.2%}**

## Interpretation (hypothesis)

- **B + C**: widespread look-alike activation ({n_la_flag}/{len(la)} scenes) with **heavy-tailed** pixel counts (top-10 concentration {top10_share:.1%}).
- Not consistent with **A alone** (few pathological scenes only).
"""
    return scene_rows, region_rows, md


def e0_e5_prereg() -> Tuple[dict, List[dict], dict]:
    e0_cfg_path = ROOT / "experiments/real_s1" / E0_ID / "config.yaml"
    e0_cfg = yaml.safe_load(e0_cfg_path.read_text(encoding="utf-8"))
    ck_best = ROOT / "experiments/real_s1" / E0_ID / "checkpoints/checkpoint_best.pt"
    e5_resolved = {
        "experiment_id": E5_ID,
        "reference_experiment": E0_ID,
        "dataset": "REAL_S1_V1",
        "seed": 42,
        "tile": 256,
        "model": {"name": "unet", "in_channels": 2, "base_features": 32},
        "optimizer": "AdamW",
        "lr": 0.001,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "epochs": 30,
        "patience": 6,
        "min_epochs_before_stop": 0,
        "batch_size": 2,
        "grad_accumulation": 1,
        "amp": False,
        "crops_per_image": 4,
        "positive_fraction": 0.5,
        "hard_negative_fraction": 0.0,
        "hard_negative_index": "",
        "brightness_db": 0.0,
        "dice_mode": "per_sample",
        "pos_weight": 26.0,
        "pos_weight_requested": 26.0,
        "pos_weight_source": "cli_explicit",
        "max_pos_weight": 0.0,
        "selection": "full_val",
        "val_epoch_subset": 0,
        "val_full_on_best": False,
        "workers": 0,
        "train_images": 0,
        "official_research_run": True,
        "e5_protocol_note": "E0 trained with 48-scene VAL; E5 uses Stage C full 386 VAL for official selection (pos_weight is the sole training hyperparameter change).",
    }
    cli_argv = [
        "--experiment", E5_ID, "--new", "--selection", "full_val",
        "--pos-weight", "26", "--seed", "42", "--lr", "0.001",
        "--batch-size", "2", "--no-amp", "--crops", "4",
        "--positive-fraction", "0.5", "--epochs", "30", "--patience", "6",
        "--workers", "0", "--tile", "256", "--base-features", "32",
        "--dice-mode", "per_sample", "--hard-negative-fraction", "0",
    ]
    e5_resolved["cli_argv"] = cli_argv
    e5_resolved["checkpoint_best_reference_sha256"] = _sha256(ck_best) if ck_best.is_file() else ""
    e5_resolved["manifest_sha256"] = _sha256(MANIFEST)
    e5_resolved["split_sha256"] = _sha256(SPLIT)

    fields = [
        "seed", "lr", "batch_size", "crops_per_image", "positive_fraction",
        "pos_weight", "amp", "tile", "selection", "val_scenes", "hard_negative_fraction",
    ]
    diff = []
    e0_flat = {
        "seed": e0_cfg.get("seed"),
        "lr": e0_cfg.get("lr"),
        "batch_size": e0_cfg.get("batch_size"),
        "crops_per_image": e0_cfg.get("crops_per_image"),
        "positive_fraction": e0_cfg.get("positive_fraction"),
        "pos_weight": e0_cfg.get("pos_weight"),
        "amp": e0_cfg.get("amp"),
        "tile": e0_cfg.get("tile"),
        "selection": e0_cfg.get("selection", "legacy_48_val"),
        "val_scenes": e0_cfg.get("val_scenes"),
        "hard_negative_fraction": 0.0,
    }
    e5_flat = {k: e5_resolved.get(k, e5_resolved.get(k.replace("hard_negative_fraction", "hard_negative_fraction"))) for k in fields}
    e5_flat["selection"] = "full_val"
    e5_flat["val_scenes"] = 386
    e5_flat["hard_negative_fraction"] = 0.0
    for k in fields:
        diff.append({"field": k, "e0_executed": e0_flat.get(k), "e5_planned": e5_flat.get(k),
                     "intended_diff": k == "pos_weight"})
    return e5_resolved, diff, e0_cfg


def gpu_preflight(e5_cfg: dict) -> dict:
    rep = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}
    try:
        import torch
        rep["cuda_available"] = torch.cuda.is_available()
        if rep["cuda_available"]:
            rep["gpu_name"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            rep["vram_free_mib"] = round(free / (1024 ** 2), 1)
            rep["vram_total_mib"] = round(total / (1024 ** 2), 1)
    except Exception as exc:  # noqa: BLE001
        rep["cuda_error"] = str(exc)
    try:
        from ml.utils.gpu_safety import load_policy, read_gpu_temp_once
        pol = load_policy()
        rep["thermal_pause_c"] = pol.pause_c
        rep["thermal_resume_c"] = pol.resume_c
        rep["thermal_emergency_c"] = pol.emergency_stop_c
        rep["gpu_temp_c"] = read_gpu_temp_once()
    except Exception as exc:  # noqa: BLE001
        rep["thermal_error"] = str(exc)
    dr = Path(os.environ.get("MARINEX_DATA_ROOT", Path.home() / "marinex_data"))
    rep["marinex_data_root"] = str(dr)
    rep["disk_free_gb"] = round(shutil_disk_free(dr), 2)
    rep["experiment_dir"] = str(ROOT / "experiments/real_s1" / E5_ID)
    rep["config_hash"] = hashlib.sha256(
        json.dumps(e5_cfg, sort_keys=True).encode()
    ).hexdigest()
    return rep


def shutil_disk_free(p: Path) -> float:
    import shutil
    return shutil.disk_usage(p).free / (1024 ** 3)


def run_preflight_gates(e5_cfg: dict, gpu: dict) -> Tuple[bool, List[str]]:
    fails = []
    os.environ.setdefault("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data"))
    from ml.data.real.training_preflight import check_research_training_inventory
    from ml.data.real.dataset import available_rows

    try:
        rows = available_rows(MANIFEST, strict=True)
        check_research_training_inventory(MANIFEST, SPLIT, rows=rows)
    except Exception as exc:  # noqa: BLE001
        fails.append("training_preflight: %s" % exc)
    if not gpu.get("cuda_available"):
        fails.append("CUDA not available")
    if gpu.get("gpu_temp_c") is not None and gpu.get("thermal_pause_c"):
        if gpu["gpu_temp_c"] >= gpu["thermal_pause_c"]:
            fails.append("GPU temp %.1f >= pause %.1f" % (gpu["gpu_temp_c"], gpu["thermal_pause_c"]))
    e5_dir = ROOT / "experiments/real_s1" / E5_ID
    last_ck = e5_dir / "checkpoints/checkpoint_last.pt"
    if e5_dir.exists() and any(e5_dir.iterdir()) and last_ck.is_file():
        fails.append("E5 checkpoint_last already exists (single E5 run policy)")
    return len(fails) == 0, fails


def launch_e5(e5_cfg: dict) -> int:
    py = ROOT / ".venv312/Scripts/python.exe"
    cmd = [str(py), str(ROOT / "scripts/real_s1_train.py")] + e5_cfg["cli_argv"]
    print("LAUNCH", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def build_leaderboard() -> str:
    lines = ["# Updated leaderboard (pre-E5)", ""]
    if not EVAL_ROOT.is_dir():
        return "No eval root."
    for summ in sorted(EVAL_ROOT.rglob("summary.json")):
        data = json.loads(summ.read_text(encoding="utf-8"))
        parts = summ.relative_to(EVAL_ROOT).parts
        lines.append(
            "- **%s / %s** AP_grid=%s lookalike_fpr@report=%s"
            % (
                parts[0],
                parts[1],
                data.get("ap_grid_global"),
                (data.get("at_report_threshold") or {}).get("lookalike_pixel_fpr"),
            )
        )
    return "\n".join(lines)


def compare_e0_e5() -> None:
    """Part 7 when E5 summary exists."""
    e0s = EVAL_ROOT / E0_ID / "checkpoint_best" / "summary.json"
    e5s = EVAL_ROOT / E5_ID / "checkpoint_best" / "summary.json"
    rows = []
    if e0s.is_file() and e5s.is_file():
        a = json.loads(e0s.read_text(encoding="utf-8"))
        b = json.loads(e5s.read_text(encoding="utf-8"))
        for label, key, path in [
            ("global_precision", ("at_report_threshold", "global", "precision"), ""),
            ("global_recall", ("at_report_threshold", "global", "recall"), ""),
            ("ap_grid", ("ap_grid_global",), "top"),
            ("lookalike_fpr", ("at_report_threshold", "lookalike_pixel_fpr",), "top"),
            ("object_f1", ("at_report_threshold", "objects", "object_f1"), ""),
        ]:
            def g(d, k):
                if k[0] == "top":
                    return d.get(k[1])
                cur = d
                for p in k:
                    cur = cur.get(p, {}) if isinstance(cur, dict) else {}
                return cur if not isinstance(cur, dict) else ""
            rows.append({"metric": label, "e0": g(a, key), "e5": g(b, key)})
    _write_csv("E0_E5_METRIC_COMPARISON.csv", rows)
    status = "COMPLETE" if e5s.is_file() else "E5_NOT_FINISHED"
    _write("E5_FINAL_REPORT.md", "# E5 final report\n\nStatus: **%s**\n" % status)


def _write_csv(name: str, rows: List[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch-e5", action="store_true")
    ap.add_argument("--skip-eval", action="store_true", help="skip selective checkpoint eval")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cen, sel = census()
    _write_csv("CHECKPOINT_CENSUS.csv", cen)
    _write_csv("SELECTIVE_EVALUATION.csv", sel)
    if not args.skip_eval:
        ev = run_selective_eval(cen, max_runs=3)
        _write_csv("SELECTIVE_EVAL_RUN_LOG.csv", ev)
    _write("UPDATED_LEADERBOARD.md", build_leaderboard())

    npz = EVAL_ROOT / E0_ID / "checkpoint_best" / "scenes.npz"
    scenes, regions, fp_md = fp_decomposition(npz)
    _write_csv("SCENE_FP_DECOMPOSITION.csv", scenes)
    _write_csv("REGION_FP_DECOMPOSITION.csv", regions)
    _write("FP_CONCENTRATION_ANALYSIS.md", fp_md)
    _write("FP_VISUAL_INDEX.md", "# FP visual index\n\nNOT AVAILABLE — no probability map archives; only `scenes.npz` count tables.\n")

    e5_cfg, diff, e0_cfg = e0_e5_prereg()
    _write_csv("E0_E5_CONFIG_DIFF.csv", diff)
    (OUT / "E5_RESOLVED_CONFIG.json").write_text(json.dumps(e5_cfg, indent=2), encoding="utf-8")
    prereg = """# E5 pre-registration

## Treatment
- **E0:** `%s` checkpoint_best (full VAL AP_grid 0.1149 documented)
- **E5:** `pos_weight=26` explicit CLI (`pos_weight_source=cli_explicit`)

## Deliberate protocol note
E0 historical training used 48 VAL scenes; E5 uses `--selection full_val` (386 scenes) per Stage C.

## CLI proof
```json
%s
```
""" % (E0_ID, json.dumps(e5_cfg["cli_argv"], indent=2))
    _write("E5_PREREGISTRATION.md", prereg)

    gpu = gpu_preflight(e5_cfg)
    (OUT / "GPU_PREFLIGHT.json").write_text(json.dumps(gpu, indent=2), encoding="utf-8")
    ok, fails = run_preflight_gates(e5_cfg, gpu)
    _write("PREFLIGHT_GATES.md", "# Preflight\n\nPASS: **%s**\n\n%s" % (ok, "\n".join(f"- {f}" for f in fails)))

    rc = 0
    if args.launch_e5:
        if not ok:
            print("REFUSE launch:", fails, flush=True)
            return 2
        rc = launch_e5(e5_cfg)
    compare_e0_e5()
    print("pre_e5 ->", OUT, "gates", ok, "launch_rc", rc)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())