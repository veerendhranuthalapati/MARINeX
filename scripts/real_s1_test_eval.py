"""
Evaluate checkpoint_best on the held-out TEST split (threshold from metrics.json VAL scan).
Resumable: writes progress after each scene to avoid OOM and survive interrupts.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.metrics import compute_pixel_metrics
from scripts.real_s1_train import (
    MANIFEST_CSV,
    SPLIT_JSON,
    available_rows,
    build_model,
    device_info,
    evaluate_split,
)

AUC_SAMPLE_PER_SCENE = 50_000
AUC_SAMPLE_SEED = 42


def _split_map(split_data: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    for split_name, sample_ids in split_data["splits"].items():
        for sid in sample_ids:
            m[sid] = split_name.upper()
    return m


def _confusion_at_threshold(probs: np.ndarray, mask: np.ndarray, thr: float) -> dict[str, int]:
    t = mask.ravel().astype(np.uint8)
    p = (probs >= thr).astype(np.uint8).ravel()
    return {
        "tp": int(np.sum((t == 1) & (p == 1))),
        "fp": int(np.sum((t == 0) & (p == 1))),
        "fn": int(np.sum((t == 1) & (p == 0))),
        "tn": int(np.sum((t == 0) & (p == 0))),
    }


def _auc_sample(probs: np.ndarray, mask: np.ndarray, n: int, rng: np.random.Generator):
    t = mask.ravel().astype(np.uint8)
    pr = probs.ravel().astype(np.float32)
    if t.size <= n:
        return t.copy(), pr.copy()
    idx = rng.choice(t.size, size=n, replace=False)
    return t[idx], pr[idx]


def _merge_confusion(acc: dict[str, int], part: dict[str, int]) -> None:
    for k in ("tp", "fp", "fn", "tn"):
        acc[k] = acc.get(k, 0) + part[k]


def _append_auc(path_t: Path, path_p: Path, st: np.ndarray, sp: np.ndarray,
                rng: np.random.Generator, cap: int = 500_000) -> None:
    if path_t.exists():
        t = np.load(path_t)
        p = np.load(path_p)
        t = np.concatenate([t, st])
        p = np.concatenate([p, sp])
    else:
        t, p = st, sp
    if t.size > cap:
        idx = rng.choice(t.size, size=cap, replace=False)
        t, p = t[idx], p[idx]
    np.save(path_t, t)
    np.save(path_p, p)


def _finalize_block(conf: dict[str, int], path_t: Path, path_p: Path, thr: float,
                    n_images: int, oil_positive_pixels: int | None) -> dict:
    if path_t.exists():
        y_t = np.load(path_t).astype(np.uint8)
        y_p = np.load(path_p).astype(np.float32)
    else:
        y_t = np.array([], dtype=np.uint8)
        y_p = np.array([], dtype=np.float32)
    y_pred = (y_p >= thr).astype(np.uint8) if y_p.size else np.array([], dtype=np.uint8)
    # thr applied above for segmentation metrics at VAL-selected threshold
    if y_t.size:
        met = compute_pixel_metrics(y_t, y_pred, y_p)
    else:
        met = {}
    tp, fp, fn, tn = conf["tp"], conf["fp"], conf["fn"], conf["tn"]
    met.update({
        "iou": tp / max(tp + fp + fn, 1.0),
        "dice": (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0),
        "precision": tp / max(tp + fp, 1e-7),
        "recall": tp / max(tp + fn, 1e-7),
        "specificity": tn / max(tn + fp, 1e-7),
        "false_positive_rate": fp / max(fp + tn, 1e-7),
        "false_negative_rate": fn / max(fn + tp, 1e-7),
        "balanced_accuracy": 0.5 * (met.get("recall", 0) + met.get("specificity", 0)),
        "pixel_accuracy": (tp + tn) / max(tp + tn + fp + fn, 1.0),
        "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn, "tn_pixels": tn,
        "n_images": n_images,
        "threshold": thr,
        "total_pixels": tp + fp + fn + tn,
        "positive_pixels": tp + fn,
        "positive_fraction": round((tp + fn) / max(tp + fp + fn + tn, 1), 6),
        "oil_positive_pixels": int(oil_positive_pixels if oil_positive_pixels is not None else tp + fn),
    })
    return met


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    ap.add_argument("--eval-chunk-size", type=int, default=1)
    ap.add_argument("--eval-cooldown-ms", type=int, default=50)
    ap.add_argument("--reset", action="store_true", help="ignore saved progress")
    args = ap.parse_args()

    exp_dir = ROOT / "experiments" / "real_s1" / args.experiment
    progress_path = exp_dir / "test_eval_progress.json"
    out_path = exp_dir / "test_eval.json"
    auc_t_path = exp_dir / "test_eval_auc_true.npy"
    auc_p_path = exp_dir / "test_eval_auc_prob.npy"
    oil_t_path = exp_dir / "test_eval_oil_auc_true.npy"
    oil_p_path = exp_dir / "test_eval_oil_auc_prob.npy"

    metrics_doc = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    thr = float(metrics_doc["best"]["selected_threshold"])
    cfg = metrics_doc["config"]
    tile = int(cfg["tile"])

    rows = available_rows(MANIFEST_CSV)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = _split_map(split_data)
    test_rows = sorted(
        [r for r in rows if split_map.get(r.sample_id) == "TEST"],
        key=lambda x: x.sample_id,
    )

    if args.reset:
        for p in (progress_path, auc_t_path, auc_p_path, oil_t_path, oil_p_path, out_path):
            if p.exists():
                p.unlink()

    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
    else:
        progress = {
            "threshold": thr,
            "done_ids": [],
            "global": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "oil": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "oil_positive_pixels": 0,
            "oil_n_images": 0,
        }

    done = set(progress["done_ids"])
    pending = [r for r in test_rows if r.sample_id not in done]
    print("TEST total=%d done=%d pending=%d thr=%.2f"
          % (len(test_rows), len(done), len(pending), thr), flush=True)

    dev = device_info(args.device)
    model = build_model(
        "unet", in_channels=2, num_classes=1,
        base_features=cfg["model"]["base_features"],
    ).to(dev["device"])
    ck = torch.load(
        exp_dir / "checkpoints/checkpoint_best.pt",
        map_location=dev["device"],
        weights_only=False,
    )
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    rng = np.random.default_rng(AUC_SAMPLE_SEED)
    cooldown_s = max(0, args.eval_cooldown_ms) / 1000.0

    for i, r in enumerate(pending):
        print("[%d/%d] %s (%s)" % (i + 1, len(pending), r.sample_id, r.klass), flush=True)
        part = evaluate_split(
            model, [r], split_map, ["TEST"],
            tile=tile, device=dev["device"],
            chunk_size=max(1, args.eval_chunk_size),
            sync_every=1 if dev["device"] != "cpu" else 0,
            cooldown_s=cooldown_s,
            telemetry=None,
        )
        if not part:
            print("  skip (load failed)", flush=True)
            progress["done_ids"].append(r.sample_id)
            progress_path.write_text(json.dumps(progress), encoding="utf-8")
            continue
        rec = part[0]
        probs, mask = rec["probs"], rec["targets"]
        conf = _confusion_at_threshold(probs, mask, thr)
        _merge_confusion(progress["global"], conf)
        st, sp = _auc_sample(probs, mask, AUC_SAMPLE_PER_SCENE, rng)
        _append_auc(auc_t_path, auc_p_path, st, sp, rng)
        if r.klass == "oil":
            _merge_confusion(progress["oil"], conf)
            progress["oil_positive_pixels"] += int((mask > 0).sum())
            progress["oil_n_images"] = int(progress.get("oil_n_images", 0)) + 1
            ot, op = _auc_sample(probs, mask, AUC_SAMPLE_PER_SCENE, rng)
            _append_auc(oil_t_path, oil_p_path, ot, op, rng)
        progress["done_ids"].append(r.sample_id)
        progress_path.write_text(json.dumps(progress), encoding="utf-8")
        del probs, mask, part, rec
        gc.collect()
        if dev["device"] != "cpu":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    g_conf = progress["global"]
    oil_conf = progress["oil"]

    global_met = _finalize_block(
        g_conf, auc_t_path, auc_p_path, thr, len(progress["done_ids"]),
        None,
    )
    oil_met = None
    if oil_t_path.exists():
        oil_met = _finalize_block(
            oil_conf, oil_t_path, oil_p_path, thr,
            int(progress.get("oil_n_images", 0)),
            int(progress.get("oil_positive_pixels", 0)),
        )
        oil_met.pop("oil_only", None)
    global_met["oil_only"] = oil_met

    payload = {
        "threshold": thr,
        "split": "TEST",
        "n_scenes": len(progress["done_ids"]),
        "metrics": global_met,
    }
    out_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print("Wrote %s | iou=%.4f dice=%.4f" % (out_path, global_met["iou"], global_met["dice"]),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
