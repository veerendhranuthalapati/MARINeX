"""
REAL_S1 retrain campaign v2 — fixed-protocol VAL evaluation (M1–M6).

Inference may use CUDA under GPU lock; aggregation is CPU-only from JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.real.dataset import available_rows, normalize_raster, stable_tile_meta, tile_coords
from ml.evaluation.retrain_eval_core import (
    OBJECT_SEARCH_GRID,
    EVAL_PROTOCOL_VERSION,
    THR_GRID,
    SceneLoadError,
    aggregate_metrics,
    apply_object_metrics_to_record,
    audit_object_metric_coverage,
    evaluation_identity_hash,
    hash_sorted_ids,
    iter_done_sample_ids,
    load_jsonl_records,
    missing_object_thresholds,
    object_thresholds_required,
    reference_gate_a2,
    reference_gate_r1,
    repair_jsonl_to_last_valid,
    scene_record,
    sha256_file,
    threshold_at_oil_pixel_recall,
    validate_manifest_compatibility,
    validate_record_provenance,
)
from ml.models.registry import build_model
from ml.training.retrain_runtime import Heartbeat, JobLock, LOCK_BUSY, alive, keep_awake
from ml.training.retrain_v2_scene_norm import apply_scene_norm_median, read_sidecar
from ml.training.retrain_v2_split import assert_split_rows, filter_train_val

MANIFEST = ROOT / "data/manifests/REAL_S1_V1.csv"
SPLIT = ROOT / "data/splits/real_s1_v1_split.json"
LEGACY_EXPERIMENTS = ROOT / "experiments/real_s1"
RUNS = LEGACY_EXPERIMENTS
GPU_LOCK = LEGACY_EXPERIMENTS / ".retrain_v2_gpu.lock"


def resolve_experiments_root(explicit: str) -> Path:
    if explicit:
        return Path(explicit)
    return LEGACY_EXPERIMENTS


def data_root() -> Path:
    r = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    return Path(r).expanduser() if r else Path.home() / "marinex_data"


def load_pair_strict(row) -> Tuple[Any, Any]:
    from scripts.real_s1_train import _load_pair
    try:
        img, mask = _load_pair(row)
    except Exception as exc:
        raise SceneLoadError(row.sample_id, exc) from exc
    if img is None or mask is None:
        raise SceneLoadError(row.sample_id, RuntimeError("load_pair returned None"))
    return img, mask


def scene_norm_for_row(img, sid: str, cfg: dict, sidecar: dict) -> np.ndarray:
    sn = cfg.get("retrain_v2", {}).get("scene_norm") or cfg.get("scene_norm")
    if not sn or not isinstance(sn, dict) or sn.get("mode") != "median":
        return img
    sc = sidecar.get(sid)
    if not sc or not isinstance(sc, dict):
        return img
    gv = float(sn.get("global_vv_median", 0.0))
    gh = float(sn.get("global_vh_median", 0.0))
    return apply_scene_norm_median(
        img, float(sc["vv_median"]), float(sc["vh_median"]), gv, gh)


@torch.no_grad()
def infer_scene(
    model,
    img,
    tile: int,
    device: torch.device,
    safety=None,
    pacing: Optional[Dict[str, Any]] = None,
):
    import numpy as np
    h, w = img.shape[:2]
    if img.ndim == 2:
        img = img[..., None]
    prob = np.zeros((h, w), dtype=np.float32)
    pacing = pacing or EVAL_PACING
    chunk = int(pacing.get("chunk_size", 4))
    sync_every = int(pacing.get("sync_every", 2))
    cooldown_ms = float(pacing.get("cooldown_ms", 500))
    coords = list(tile_coords(h, w, tile))
    chunks = 0
    for ci, (y1, y2, x1, x2) in enumerate(coords):
        if safety is not None and ci % chunk == 0:
            safety.check()
        patch = img[y1:y2, x1:x2]
        if patch.shape[0] != tile or patch.shape[1] != tile:
            continue
        t = torch.from_numpy(patch.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
        p = torch.sigmoid(model(t)).squeeze().cpu().numpy()
        prob[y1:y2, x1:x2] = p
        chunks += 1
        if device.type == "cuda" and chunks % chunk == 0:
            if sync_every and (chunks // chunk) % sync_every == 0:
                torch.cuda.synchronize()
            if cooldown_ms > 0:
                time.sleep(cooldown_ms / 1000.0)
            if safety is not None:
                safety.check()
    return prob


def val_rows_and_ids() -> Tuple[List, Set[str], dict]:
    split_map = stable_tile_meta([], SPLIT)
    rows = filter_train_val(available_rows(MANIFEST), split_map)
    assert_split_rows(rows, split_map, "retrain_eval")
    val_rows = [r for r in rows if split_map[r.sample_id] == "VAL"]
    required = {r.sample_id for r in val_rows}
    parent_map = {r.sample_id: r.parent_scene_id for r in val_rows}
    return val_rows, required, parent_map


def report_threshold(exp_dir: Path) -> float:
    mj = exp_dir / "metrics.json"
    if mj.exists():
        mj_data = json.loads(mj.read_text(encoding="utf-8"))
        rt = mj_data.get("best", {}).get("report_threshold")
        if rt is not None:
            return float(rt)
    raise ValueError("report_threshold not available for %s; pass --fixed-report-threshold" % exp_dir.name)


EVAL_PACING = {"chunk_size": 4, "sync_every": 2, "cooldown_ms": 500}


def _make_eval_safety(device: torch.device, log_dir: Path):
    if device.type != "cuda":
        return None
    import argparse
    from scripts.real_s1_train import make_safety_watcher

    logs = log_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        print(msg, flush=True)
        with (logs / "eval_thermal.log").open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    ns = argparse.Namespace(thermal_pause_c=None, thermal_resume_c=None, thermal_emergency_c=None)
    return make_safety_watcher(ns, None, _log, "cuda", log_dir=str(logs))


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def aggregate_only(
    exp_id: str,
    out_path: Path,
    jsonl_path: Path,
    checkpoint: str = "checkpoint_best.pt",
    check_a2: bool = False,
    check_r1: bool = False,
    experiments_root: Optional[Path] = None,
    fixed_report_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """CPU-only aggregation from durable JSONL; no model or rasters."""
    exp_dir = resolve_experiments_root(str(experiments_root) if experiments_root else "") / exp_id
    _, required, _ = val_rows_and_ids()
    manifest_path = jsonl_path.with_name("eval_run_manifest.json")
    if not manifest_path.is_file():
        raise ValueError("missing immutable inference manifest: %s" % manifest_path)
    inference_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = set(inference_manifest.get("required_sample_ids") or [])
    if not required:
        _, required, _ = val_rows_and_ids()
    records, meta = load_jsonl_records(jsonl_path, required)
    for rec in records:
        validate_record_provenance(rec, inference_manifest)
    if not meta.get("complete"):
        return {"complete": False, "jsonl_meta": meta, "n_done": len(records), "n_val": len(required)}
    ck_path = exp_dir / "checkpoints" / checkpoint
    ck_sha = sha256_file(ck_path) if ck_path.exists() else ""
    man_sha = ""
    mh = exp_dir / "dataset_manifest_hash.txt"
    if mh.exists():
        man_sha = mh.read_text(encoding="utf-8").strip()
    if fixed_report_threshold is not None:
        rep_thr = float(fixed_report_threshold)
    elif check_a2:
        rep_thr = 0.92
    elif check_r1:
        rep_thr = 0.91
    else:
        rep_thr = report_threshold(exp_dir)
    metrics = aggregate_metrics(records, rep_thr, checkpoint_sha256=ck_sha, manifest_sha256=man_sha)
    metrics["complete"] = True
    metrics["jsonl_meta"] = meta
    metrics["per_scene_jsonl"] = str(jsonl_path)
    metrics["experiment_id"] = exp_id
    metrics["elapsed_s"] = sum(float(r.get("scene_seconds") or 0) for r in records)
    if check_a2:
        metrics["a2_gate"] = reference_gate_a2(metrics)
    if check_r1:
        metrics["r1_gate"] = reference_gate_r1(metrics)
    write_manifest(out_path, metrics)
    agg_meta = {
        "kind": "aggregation",
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "inference_manifest": str(manifest_path),
        "evaluation_id": inference_manifest.get("evaluation_id"),
        "experiment_id": exp_id,
        "n_val_scenes": len(records),
        "report_threshold": metrics.get("report_threshold"),
        "per_scene_jsonl": str(jsonl_path),
        "complete": True,
    }
    write_manifest(jsonl_path.with_name("eval_aggregate_meta.json"), agg_meta)
    return metrics


def build_eval_manifest(
    *,
    exp_id: str,
    exp_dir: Path,
    checkpoint: str,
    val_rows,
    required: Set[str],
    parent_map: dict,
    jsonl_path: Path,
) -> dict:
    ck_path = exp_dir / "checkpoints" / checkpoint
    mh = exp_dir / "dataset_manifest_hash.txt"
    cfg_text = (exp_dir / "config.yaml").read_text(encoding="utf-8")
    body = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "implementation": "scripts/retrain_eval.py",
        "experiment_id": exp_id,
        "checkpoint_path": str(ck_path),
        "checkpoint_sha256": sha256_file(ck_path) if ck_path.is_file() else None,
        "config_sha256": hashlib.sha256(cfg_text.encode("utf-8")).hexdigest(),
        "split_path": str(SPLIT),
        "manifest_csv": str(MANIFEST),
        "manifest_sha256": mh.read_text(encoding="utf-8").strip() if mh.is_file() else None,
        "required_sample_ids": sorted(required),
        "required_ids_sha256": hash_sorted_ids(required),
        "parent_scene_by_sample_id": parent_map,
        "jsonl_path": str(jsonl_path),
        "threshold_grid_pixel": list(THR_GRID),
        "threshold_grid_object": list(OBJECT_SEARCH_GRID),
        "preprocess": "normalize_raster clip(-50,10); VV_VH; mask>0",
        "component_rule": "8-connected min_area=10",
    }
    body["evaluation_id"] = evaluation_identity_hash(body)
    return body


def complete_object_metrics_for_jsonl(
    exp_id: str,
    jsonl_path: Path,
    checkpoint: str,
    device: torch.device,
    *,
    experiments_root: Optional[Path] = None,
    fixed_report_threshold: Optional[float] = None,
) -> dict:
    """GPU completion pass: fill object metrics at data-dependent thresholds (e.g. oil-recall 0.94)."""
    import yaml

    manifest_path = jsonl_path.with_name("eval_run_manifest.json")
    if not manifest_path.is_file():
        raise ValueError("missing eval_run_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = set(manifest["required_sample_ids"])
    records, meta = load_jsonl_records(jsonl_path, required)
    if not meta.get("complete"):
        raise ValueError("jsonl incomplete: %s" % meta)
    for rec in records:
        validate_record_provenance(rec, manifest)

    exp_dir = resolve_experiments_root(str(experiments_root) if experiments_root else "") / exp_id
    rep_thr = float(fixed_report_threshold) if fixed_report_threshold is not None else report_threshold(exp_dir)
    oil50 = threshold_at_oil_pixel_recall(records, 0.50)
    obj_required = object_thresholds_required(rep_thr, oil50)
    coverage = audit_object_metric_coverage(records, obj_required)
    if not coverage:
        return {"patched": 0, "required_object_thresholds": list(obj_required), "oil_pixel_recall_50": oil50}

    patch_by_id = {sid: miss for sid, miss in coverage}
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    tile = int(cfg.get("tile", 256))
    bf = int(cfg.get("model", {}).get("base_features", 32))
    val_rows, _, _ = val_rows_and_ids()
    row_by_id = {r.sample_id: r for r in val_rows}
    sidecar = read_sidecar(data_root() / "_retrain_v2/scene_stats_sidecar.csv")
    safety = _make_eval_safety(device, jsonl_path.parent)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=bf).to(device)
    ck = torch.load(exp_dir / "checkpoints" / checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model_state_dict") or ck)
    model.eval()

    by_id = {r["sample_id"]: r for r in records}
    patched = 0

    def _flush_jsonl() -> None:
        ordered_local = [by_id[s] for s in sorted(required)]
        tmp = jsonl_path.with_suffix(".complete_tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in ordered_local:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        tmp.replace(jsonl_path)

    try:
        for sid, miss_thrs in sorted(patch_by_id.items()):
            if safety is not None:
                safety.check()
            r = row_by_id[sid]
            t0 = time.perf_counter()
            img, mask = load_pair_strict(r)
            img = scene_norm_for_row(img, sid, cfg, sidecar)
            if img.ndim == 2:
                img = normalize_raster(img[..., None])
            t_load = time.perf_counter() - t0
            t1 = time.perf_counter()
            probs = infer_scene(model, img, tile, device, safety=safety, pacing=EVAL_PACING)
            t_infer = time.perf_counter() - t1
            t2 = time.perf_counter()
            by_id[sid] = apply_object_metrics_to_record(by_id[sid], probs, mask, miss_thrs)
            by_id[sid]["evaluation_id"] = manifest["evaluation_id"]
            rec_secs = t_load + t_infer + (time.perf_counter() - t2)
            by_id[sid]["scene_seconds"] = round(rec_secs, 3)
            by_id[sid].setdefault("timing_seconds", {})
            by_id[sid]["timing_seconds"].update({
                "load": round(t_load, 3), "infer": round(t_infer, 3),
                "record_patch": round(time.perf_counter() - t2, 3), "total": round(rec_secs, 3),
            })
            patched += 1
            _flush_jsonl()
            if patched % 10 == 0:
                print("complete object metrics %d/%d" % (patched, len(patch_by_id)), flush=True)
    finally:
        if hasattr(safety, "close"):
            safety.close()

    bak = jsonl_path.parent / ("jsonl_backups/%s.pre_complete_%s.jsonl" % (
        jsonl_path.stem, hashlib.sha256(jsonl_path.read_bytes()).hexdigest()[:10]))
    bak.parent.mkdir(parents=True, exist_ok=True)
    if jsonl_path.is_file():
        bak.write_bytes(jsonl_path.read_bytes())
    return {
        "patched": patched,
        "required_object_thresholds": list(obj_required),
        "backup": str(bak),
        "oil_pixel_recall_50": oil50,
    }


def infer_to_jsonl(
    exp_id: str,
    jsonl_path: Path,
    checkpoint: str,
    device: torch.device,
    max_scenes: int = 0,
    experiments_root: Optional[Path] = None,
) -> dict:
    import yaml
    exp_dir = resolve_experiments_root(str(experiments_root) if experiments_root else "") / exp_id
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    tile = int(cfg.get("tile", 256))
    bf = int(cfg.get("model", {}).get("base_features", 32))
    val_rows, required, parent_map = val_rows_and_ids()
    sidecar = read_sidecar(data_root() / "_retrain_v2/scene_stats_sidecar.csv")
    manifest_path = jsonl_path.with_name("eval_run_manifest.json")
    manifest = build_eval_manifest(
        exp_id=exp_id, exp_dir=exp_dir, checkpoint=checkpoint,
        val_rows=val_rows, required=required, parent_map=parent_map, jsonl_path=jsonl_path,
    )
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest_compatibility(existing, manifest)
        manifest = existing
    elif not jsonl_path.exists() or jsonl_path.stat().st_size == 0:
        write_manifest(manifest_path, manifest)
    else:
        raise ValueError(
            "jsonl exists without eval_run_manifest.json; use a new evaluation directory"
        )
    if jsonl_path.exists():
        repair_info = repair_jsonl_to_last_valid(jsonl_path, backup_dir=jsonl_path.parent / "jsonl_backups")
        if repair_info.get("repaired"):
            print("repaired jsonl tail: %s" % repair_info, flush=True)
        partial, meta = load_jsonl_records(jsonl_path, required, allow_recover_tail=True)
        for rec in partial:
            validate_record_provenance(rec, manifest)
        done = {r["sample_id"] for r in partial}
    else:
        done = set()
    if len(done) >= len(required) and done >= required:
        return {"complete": True, "n": len(required)}

    audit_dir = jsonl_path.parent
    hb = Heartbeat(audit_dir, "eval", interval=30.0).start()
    safety = _make_eval_safety(device, audit_dir)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=bf).to(device)
    ck = torch.load(exp_dir / "checkpoints" / checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model_state_dict") or ck)
    model.eval()

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            wrote = 0
            for i, r in enumerate(val_rows):
                if r.sample_id in done:
                    continue
                if max_scenes and wrote >= max_scenes:
                    break
                if safety is not None:
                    safety.check()
                hb.update(scenes_done=len(done) + wrote, phase="infer")
                t0 = time.perf_counter()
                img, mask = load_pair_strict(r)
                img = scene_norm_for_row(img, r.sample_id, cfg, sidecar)
                if img.ndim == 2:
                    img = normalize_raster(img[..., None])
                t_load = time.perf_counter() - t0
                t1 = time.perf_counter()
                probs = infer_scene(model, img, tile, device, safety=safety, pacing=EVAL_PACING)
                t_infer = time.perf_counter() - t1
                t2 = time.perf_counter()
                rec = scene_record(
                    sample_id=r.sample_id,
                    parent_scene_id=parent_map.get(r.sample_id, r.parent_scene_id),
                    klass=r.klass,
                    split="VAL",
                    image_shape=img.shape,
                    total_pixels=int(img.shape[0] * img.shape[1]),
                    scene_seconds=0.0,
                    probs=probs,
                    mask=mask,
                    object_thr_grid=OBJECT_SEARCH_GRID,
                )
                t_record = time.perf_counter() - t2
                total = t_load + t_infer + t_record
                rec["scene_seconds"] = round(total, 3)
                rec["timing_seconds"] = {
                    "load": round(t_load, 3),
                    "infer": round(t_infer, 3),
                    "record": round(t_record, 3),
                    "total": round(total, 3),
                }
                rec["evaluation_id"] = manifest["evaluation_id"]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                wrote += 1
                if wrote % 5 == 0 or i + 1 == len(val_rows):
                    print("infer %d/%d %s" % (len(done) + wrote, len(val_rows), r.sample_id), flush=True)
    finally:
        hb.close()
    partial, meta = load_jsonl_records(jsonl_path, required, allow_recover_tail=True)
    return {"complete": bool(meta.get("complete")), "jsonl_meta": meta, "n_done": len(partial), "n_val": len(required)}


def evaluate_run_durable(
    exp_id: str,
    out_path: Path,
    jsonl_path: Path,
    checkpoint: str = "checkpoint_best.pt",
    check_a2: bool = False,
    check_r1: bool = False,
    device_name: str = "auto",
    max_scenes: int = 0,
    experiments_root: Optional[Path] = None,
) -> Dict[str, Any]:
    from ml.training.retrain_runtime import keep_awake
    use_cuda = device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    keep_awake(True)
    try:
        if use_cuda:
            with JobLock(GPU_LOCK, "retrain_eval.py"):
                info = infer_to_jsonl(
                    exp_id, jsonl_path, checkpoint, device,
                    max_scenes=max_scenes, experiments_root=experiments_root,
                )
        else:
            info = infer_to_jsonl(
                exp_id, jsonl_path, checkpoint, device,
                max_scenes=max_scenes, experiments_root=experiments_root,
            )
        if max_scenes:
            return {"complete": False, "probe": True, **info}
        if not info.get("complete"):
            raise SystemExit(2)
        fixed_thr = 0.92 if check_a2 else (0.91 if check_r1 else None)
        from ml.utils.gpu_safety import THERMAL_EXIT_CODE, ThermalEmergency

        def _complete():
            return complete_object_metrics_for_jsonl(
                exp_id, jsonl_path, checkpoint, device,
                experiments_root=experiments_root,
                fixed_report_threshold=fixed_thr,
            )

        try:
            if use_cuda:
                with JobLock(GPU_LOCK, "retrain_eval.py"):
                    comp = _complete()
            else:
                comp = _complete()
            if comp.get("patched"):
                print("object metric completion patched %d scenes" % comp["patched"], flush=True)
        except ThermalEmergency:
            raise SystemExit(THERMAL_EXIT_CODE)
        metrics = aggregate_only(
            exp_id, out_path, jsonl_path, checkpoint,
            check_a2=check_a2, check_r1=check_r1, experiments_root=experiments_root,
            fixed_report_threshold=fixed_thr,
        )
        if check_a2 and not metrics.get("a2_gate", {}).get("passed"):
            raise SystemExit(89)
        if check_r1 and not metrics.get("r1_gate", {}).get("passed"):
            raise SystemExit(88)
        return metrics
    except OSError as exc:
        if getattr(exc, "errno", None) == LOCK_BUSY:
            raise SystemExit(LOCK_BUSY)
        raise
    finally:
        keep_awake(False)


def evaluate_run(
    exp_id: str,
    out_dir: Optional[Path] = None,
    checkpoint: str = "checkpoint_best.pt",
    device_name: str = "auto",
) -> Dict[str, Any]:
    """Single-pass in-memory eval (used for quick checks)."""
    use_cuda = device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    jsonl = (out_dir or data_root() / "_retrain_v2" / exp_id) / "eval_scenes.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    if jsonl.exists():
        jsonl.unlink()
    infer_to_jsonl(exp_id, jsonl, checkpoint, device)
    out_json = (out_dir or jsonl.parent) / "eval_v2.json"
    return aggregate_only(exp_id, out_json, jsonl, checkpoint)


def sanity_gate_reference(device_name: str = "auto") -> Dict[str, Any]:
    targets = {"a2": ("20261105_a2_hardneg_seed42", 0.92, reference_gate_a2)}
    out = {}
    for key, (exp, _, gate_fn) in targets.items():
        audit = data_root() / "_audit_2026-12-02" / key
        audit.mkdir(parents=True, exist_ok=True)
        jsonl = audit / "per_scene.jsonl"
        out_json = audit / "eval_v2.json"
        _, req, _ = val_rows_and_ids()
        if len(iter_done_sample_ids(jsonl)) < len(req):
            evaluate_run_durable(exp, out_json, jsonl, check_a2=(key == "a2"), device_name=device_name)
        metrics = aggregate_only(exp, out_json, jsonl, check_a2=(key == "a2"))
        out[key] = {**gate_fn(metrics), "M1_oil_only": metrics["M1"]["oil_at_report_thr"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="")
    ap.add_argument("--sanity-gate", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--durable", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--per-scene", default="", help="jsonl path for per-scene durable eval")
    ap.add_argument("--check-a2", action="store_true")
    ap.add_argument("--check-r1", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--checkpoint", default="checkpoint_best.pt")
    ap.add_argument("--experiments-root", default="",
                    help="experiment directory root (default experiments/real_s1)")
    ap.add_argument("--fixed-report-threshold", type=float, default=0.0,
                    help="override report threshold for aggregation (reference gates)")
    ap.add_argument("--complete-object-metrics", action="store_true",
                    help="fill missing object metrics at data-dependent thresholds (GPU)")
    args = ap.parse_args()
    exp_root = Path(args.experiments_root) if args.experiments_root else None
    if args.sanity_gate:
        r = sanity_gate_reference(device_name=args.device)
        print(json.dumps(r, indent=2))
        if not all(v.get("passed") for v in r.values()):
            raise SystemExit("sanity gate FAILED")
        return
    if not args.experiment:
        raise SystemExit("--experiment required unless --sanity-gate")

    if args.check_a2 or args.check_r1 or args.durable or args.complete_object_metrics:
        from ml.training.post_audit_reference import (
            A2_CHECKPOINT_SHA,
            A2_EXPERIMENT_ID,
            R1_CHECKPOINT_SHA,
            R1_EXPERIMENT_ID,
            verify_reference_checkpoint,
        )
        if args.check_a2:
            if args.experiment != A2_EXPERIMENT_ID:
                raise SystemExit(
                    "reference a2 requires experiment %s, got %s" % (A2_EXPERIMENT_ID, args.experiment)
                )
            v = verify_reference_checkpoint(A2_EXPERIMENT_ID, A2_CHECKPOINT_SHA)
            if not v.get("ok"):
                raise SystemExit("a2 checkpoint identity failed: %s" % v)
        if args.check_r1:
            if args.experiment != R1_EXPERIMENT_ID:
                raise SystemExit(
                    "reference R1 requires experiment %s, got %s" % (R1_EXPERIMENT_ID, args.experiment)
                )
            v = verify_reference_checkpoint(R1_EXPERIMENT_ID, R1_CHECKPOINT_SHA)
            if not v.get("ok"):
                raise SystemExit("R1 checkpoint identity failed: %s" % v)

    od = Path(args.out) if args.out else None
    if args.complete_object_metrics:
        if not args.experiment or not args.per_scene:
            raise SystemExit("--complete-object-metrics requires --experiment and --per-scene")
        use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        device = torch.device("cuda" if use_cuda else "cpu")
        fixed = args.fixed_report_threshold or None
        if args.check_a2:
            fixed = fixed or 0.92
        if args.check_r1:
            fixed = fixed or 0.91
        from ml.utils.gpu_safety import THERMAL_EXIT_CODE, ThermalEmergency

        try:
            if use_cuda:
                with JobLock(GPU_LOCK, "retrain_eval.py"):
                    out = complete_object_metrics_for_jsonl(
                        args.experiment, Path(args.per_scene), args.checkpoint, device,
                        experiments_root=exp_root, fixed_report_threshold=fixed,
                    )
            else:
                out = complete_object_metrics_for_jsonl(
                    args.experiment, Path(args.per_scene), args.checkpoint, device,
                    experiments_root=exp_root, fixed_report_threshold=fixed,
                )
        except ThermalEmergency:
            raise SystemExit(THERMAL_EXIT_CODE)
        print(json.dumps(out, indent=2))
        return
    if args.aggregate_only:
        if not od or not args.per_scene:
            raise SystemExit("--aggregate-only requires --out and --per-scene")
        fixed = args.fixed_report_threshold or None
        if args.check_a2:
            fixed = fixed or 0.92
        if args.check_r1:
            fixed = fixed or 0.91
        m = aggregate_only(
            args.experiment, od, Path(args.per_scene),
            checkpoint=args.checkpoint, check_a2=args.check_a2, check_r1=args.check_r1,
            experiments_root=exp_root, fixed_report_threshold=fixed,
        )
        print(json.dumps(m, indent=2))
        if args.check_a2 and not m.get("a2_gate", {}).get("passed"):
            raise SystemExit(89)
        if args.check_r1 and not m.get("r1_gate", {}).get("passed"):
            raise SystemExit(88)
        return
    if args.durable:
        if not od or not args.per_scene:
            raise SystemExit("--durable requires --out and --per-scene")
        m = evaluate_run_durable(
            args.experiment, od, Path(args.per_scene), checkpoint=args.checkpoint,
            check_a2=args.check_a2, check_r1=args.check_r1, device_name=args.device,
            max_scenes=args.max_scenes, experiments_root=exp_root,
        )
    else:
        m = evaluate_run(args.experiment, od, checkpoint=args.checkpoint, device_name=args.device)
    print(json.dumps(m, indent=2))
    if m.get("probe") or not m.get("complete", True):
        raise SystemExit(0 if m.get("probe") else 2)
    if args.check_a2 and not m.get("a2_gate", {}).get("passed"):
        raise SystemExit(89)
    if args.check_r1 and not m.get("r1_gate", {}).get("passed"):
        raise SystemExit(88)


if __name__ == "__main__":
    main()