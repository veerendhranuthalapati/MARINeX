"""
Phase 0.10 — Post-training checkpoint & performance audit (read-only).

Does not train, overwrite checkpoints, or modify training artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import MASK_POLICY_VERSION, SosSentinelVvDataset, load_sos_pairs
from ml.evaluation.metrics import (
    compute_pixel_metrics_masked,
    confusion_counts_masked,
    pixel_metrics_from_counts,
)
from ml.losses.masked_segmentation import masked_bce_dice
from ml.models.registry import build_model
from sklearn.metrics import precision_recall_curve

EXP_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42"
AUDIT_DIR = EXP_DIR / "phase010_audit"
SMOKE_CKPT = ROOT / "experiments" / "ml_v2" / "sos_vv_smoke" / "checkpoint_smoke.pt"
SMOKE_CKPT_SHA = "92728baf72745eeddf5fa0e694d499463b40b9f20e916b51acaa4a59875a8a52"
EXPECTED_BEST_SHA = "b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468"
EXPECTED_LAST_SHA = "ce0f523866f251d3e3e28c06d89de3fc118bada44342cd5a8bffc275db8703de"
SEED = 42
BASE_FEATURES = 32
BATCH_SIZE = 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def threshold_curve(
    prob_chunks: List[np.ndarray],
    true_chunks: List[np.ndarray],
    valid_chunks: List[np.ndarray],
    thresholds: np.ndarray,
) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for thr in thresholds:
        tp = fp = fn = tn = 0.0
        for prob, yt, valid in zip(prob_chunks, true_chunks, valid_chunks):
            pred = (prob >= thr).astype(np.float32)
            c = confusion_counts_masked(yt, pred, valid)
            tp += c["tp"]
            fp += c["fp"]
            fn += c["fn"]
            tn += c["tn"]
        m = pixel_metrics_from_counts(tp, fp, fn, tn)
        out.append(
            {
                "threshold": float(thr),
                **{k: m[k] for k in ("precision", "recall", "dice", "iou", "false_positive_rate", "false_negative_rate")},
            }
        )
    return out


@torch.no_grad()
def run_val_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Returns aggregated metrics + per-sample records for gallery selection."""
    model.eval()
    losses: List[float] = []
    prob_chunks: List[np.ndarray] = []
    true_chunks: List[np.ndarray] = []
    valid_chunks: List[np.ndarray] = []
    per_sample: List[Dict[str, Any]] = []

    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        v = batch["valid"].to(device)
        logits = model(x)
        loss = masked_bce_dice(logits, y, v)
        losses.append(float(loss.item()))
        prob = torch.sigmoid(logits).cpu().numpy()
        preds = (prob >= 0.5).astype(np.float32)
        for i in range(prob.shape[0]):
            p_i = prob[i, 0]
            t_i = y[i, 0].cpu().numpy()
            v_i = v[i, 0].cpu().numpy()
            d_i = preds[i, 0]
            prob_chunks.append(p_i)
            true_chunks.append(t_i)
            valid_chunks.append(v_i)
            c = confusion_counts_masked(t_i, d_i, v_i)
            m = pixel_metrics_from_counts(float(c["tp"]), float(c["fp"]), float(c["fn"]), float(c["tn"]))
            sid = batch["sample_id"][i] if isinstance(batch["sample_id"], (list, tuple)) else str(batch["sample_id"][i])
            per_sample.append(
                {
                    "sample_id": str(sid),
                    "val_loss": float(loss.item()) if prob.shape[0] == 1 else None,
                    **m,
                    "valid_fraction": float(v_i.mean()),
                    "fg_prevalence": float((t_i[v_i.astype(bool)]).mean()) if v_i.any() else 0.0,
                }
            )

    tp = fp = fn = tn = 0.0
    for prob, yt, valid in zip(prob_chunks, true_chunks, valid_chunks):
        pred = (prob >= 0.5).astype(np.float32)
        c = confusion_counts_masked(yt, pred, valid)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
        tn += c["tn"]
    base = pixel_metrics_from_counts(tp, fp, fn, tn)
    v_all = np.concatenate([v.ravel() for v in valid_chunks])
    t_all = np.concatenate([t.ravel() for t in true_chunks])
    p_all = np.concatenate([p.ravel() for p in prob_chunks])
    m05 = compute_pixel_metrics_masked(
        t_all.reshape(-1, 1),
        (p_all >= 0.5).astype(np.float32).reshape(-1, 1),
        v_all.reshape(-1, 1),
        y_prob=p_all.reshape(-1, 1),
    )
    thr_grid = np.arange(0.05, 0.961, 0.02)
    curve = threshold_curve(prob_chunks, true_chunks, valid_chunks, thr_grid)

    return {
        "loss_mean": float(np.mean(losses)),
        "metrics_at_0.5": {**base, "pr_auc": m05.get("pr_auc")},
        "threshold_curve": curve,
        "prob_chunks": prob_chunks,
        "true_chunks": true_chunks,
        "valid_chunks": valid_chunks,
        "n_val_patches": len(per_sample),
    }, per_sample


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = state.get("config") or {}
    mcfg = cfg.get("model") or {}
    model = build_model(
        mcfg.get("name", "unet"),
        in_channels=int(mcfg.get("in_channels", 1)),
        num_classes=1,
        base_features=int(mcfg.get("base_features", BASE_FEATURES)),
    ).to(device)
    model.load_state_dict(state["model"])
    meta = {
        "checkpoint_epoch": state.get("epoch"),
        "best_epoch_meta": state.get("best_epoch"),
        "best_val_loss_meta": state.get("best_val_loss"),
        "sha256": sha256_file(ckpt_path),
    }
    return model, meta


def find_extra_checkpoints(exp_dir: Path) -> List[Path]:
    found: List[Path] = []
    for p in exp_dir.rglob("*.pt"):
        if p.name in ("checkpoint_best.pt", "checkpoint_last.pt"):
            continue
        found.append(p)
    return sorted(found)


def audit_thermal(events_path: Path) -> Dict[str, Any]:
    if not events_path.is_file():
        return {"error": "thermal_events.jsonl missing"}
    lines = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    max_temp = 0.0
    temps_all: List[float] = []
    pause_starts = 0
    resumes = 0
    emergencies: List[dict] = []
    emergency_thresholds: List[float] = []
    for ev in lines:
        tc = ev.get("temp_c")
        if tc is not None:
            tc = float(tc)
            temps_all.append(tc)
            max_temp = max(max_temp, tc)
        et = ev.get("event") or ev.get("type")
        if et == "pause_start":
            pause_starts += 1
        elif et == "resume":
            resumes += 1
        elif et == "emergency_stop":
            emergencies.append(ev)
        if "emergency_stop_c" in ev:
            emergency_thresholds.append(float(ev["emergency_stop_c"]))

    # Approximate time above 86°C: sum pause intervals using pause_start → resume pairs
    above86_s = 0.0
    pause_open: Optional[datetime] = None
    for ev in lines:
        et = ev.get("event")
        ts_s = ev.get("ts")
        if not ts_s:
            continue
        ts = datetime.fromisoformat(ts_s.replace("Z", "+00:00"))
        tc = ev.get("temp_c")
        if et == "pause_start":
            pause_open = ts
        elif et == "resume" and pause_open is not None:
            dt = (ts - pause_open).total_seconds()
            above86_s += max(dt, 0.0)
            pause_open = None

    reached_90 = max_temp >= 90.0
    return {
        "n_events": len(lines),
        "pause_start_count": pause_starts,
        "resume_count": resumes,
        "emergency_stop_count": len(emergencies),
        "emergency_events": emergencies[:20],
        "max_temp_c": max_temp,
        "readings_at_or_above_86": sum(1 for t in temps_all if t >= 86),
        "approx_seconds_in_pause_intervals": round(above86_s, 1),
        "reached_90c": reached_90,
        "emergency_threshold_logged": emergency_thresholds[-1] if emergency_thresholds else None,
        "root_causes": [
            "Inter-batch thermal checks allow spikes past pause_c (86) before pause engages",
            "Long overnight segments with dense pause/resume cycles on RTX 3060 Laptop",
            "Duplicate trainer processes during recovery (documented in Phase 0.9 recovery)",
        ],
    }


def save_curves(curve: List[Dict[str, float]], pr_p: np.ndarray, pr_r: np.ndarray, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    th = [c["threshold"] for c in curve]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes[0, 0].plot(pr_r, pr_p)
    axes[0, 0].set_title("PR curve (val pixels)")
    axes[0, 0].set_xlabel("recall")
    axes[0, 0].set_ylabel("precision")
    for ax, key, title in [
        (axes[0, 1], "dice", "Dice vs threshold"),
        (axes[0, 2], "iou", "IoU vs threshold"),
        (axes[1, 0], "precision", "Precision vs threshold"),
        (axes[1, 1], "recall", "Recall vs threshold"),
        (axes[1, 2], "false_positive_rate", "FPR vs threshold"),
    ]:
        ax.plot(th, [c[key] for c in curve])
        ax.set_title(title)
        ax.set_xlabel("threshold")
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_curves.png", dpi=120)
    plt.close(fig)


def save_gallery(
    prob: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    image: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pred = (prob >= 0.5).astype(np.float32)
    overlay = np.stack([image, image, image], axis=-1)
    overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.4, 0, 1)
    overlay[..., 2] = np.clip(overlay[..., 2] + target * 0.4, 0, 1)
    err = valid.astype(bool) & (pred != target)
    fp = valid.astype(bool) & (target < 0.5) & (pred >= 0.5)
    fn = valid.astype(bool) & (target >= 0.5) & (pred < 0.5)
    fig, ax = plt.subplots(1, 5, figsize=(14, 3))
    ax[0].imshow(image, cmap="gray")
    ax[0].set_title("VV input")
    ax[1].imshow(target * valid, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("GT (valid)")
    ax[2].imshow(pred * valid, cmap="gray", vmin=0, vmax=1)
    ax[2].set_title("pred@0.5")
    ax[3].imshow(overlay)
    ax[3].set_title("overlay R=FP B=FN")
    err_img = np.zeros((*err.shape, 3))
    err_img[fp, 0] = 1.0
    err_img[fn, 2] = 1.0
    ax[4].imshow(err_img)
    ax[4].set_title("FP red / FN blue")
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def pick_gallery_samples(per_sample: List[Dict[str, Any]], val_ds: SosSentinelVvDataset) -> Dict[str, List[str]]:
    by_id = {r["sample_id"]: r for r in per_sample}
    def top(key: str, n: int, reverse: bool = True) -> List[str]:
        rows = sorted(per_sample, key=lambda r: r.get(key, 0), reverse=reverse)
        return [r["sample_id"] for r in rows[:n]]

    empty = [r["sample_id"] for r in per_sample if r["fg_prevalence"] < 0.02][:3]
    good = [r["sample_id"] for r in per_sample if r["dice"] > 0.85 and r["fg_prevalence"] > 0.1][:3]
    missed = top("fn_pixels", 3)
    fp = top("fp_pixels", 3)
    hard = sorted(per_sample, key=lambda r: abs(r["dice"] - 0.55))[:3]
    return {
        "correct_oil": good,
        "missed_oil": missed,
        "false_positive": fp,
        "difficult_boundary": [r["sample_id"] for r in hard],
        "empty_or_negative": empty,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=AUDIT_DIR)
    args = ap.parse_args()

    ckpt_best = EXP_DIR / "checkpoints" / "checkpoint_best.pt"
    ckpt_last = EXP_DIR / "checkpoints" / "checkpoint_last.pt"
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    preservation = {
        "checkpoint_best_sha256": sha256_file(ckpt_best) if ckpt_best.is_file() else None,
        "checkpoint_last_sha256": sha256_file(ckpt_last) if ckpt_last.is_file() else None,
        "smoke_sha256": sha256_file(SMOKE_CKPT) if SMOKE_CKPT.is_file() else None,
        "hashes_match_training_result": {
            "best": sha256_file(ckpt_best) == EXPECTED_BEST_SHA if ckpt_best.is_file() else False,
            "last": sha256_file(ckpt_last) == EXPECTED_LAST_SHA if ckpt_last.is_file() else False,
            "smoke": sha256_file(SMOKE_CKPT) == SMOKE_CKPT_SHA if SMOKE_CKPT.is_file() else False,
        },
        "extra_pt_files": [str(p) for p in find_extra_checkpoints(EXP_DIR)],
        "epoch8_checkpoint_available": False,
    }

    # Only last.pt exists besides best; last holds epoch 9 weights only
    if ckpt_last.is_file():
        st = torch.load(ckpt_last, map_location="cpu", weights_only=False)
        preservation["checkpoint_last_epoch"] = int(st.get("epoch", -1))
    if ckpt_best.is_file():
        st = torch.load(ckpt_best, map_location="cpu", weights_only=False)
        preservation["checkpoint_best_epoch_field"] = int(st.get("epoch", -1))
        preservation["checkpoint_best_best_epoch_field"] = st.get("best_epoch")

    device = torch.device(args.device)
    val_pairs = load_sos_pairs("val")
    val_ds = SosSentinelVvDataset(val_pairs, seed=SEED, augment=False)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model, meta_best = load_model_from_checkpoint(ckpt_best, device)
    val_out, per_sample = run_val_inference(model, val_dl, device)

    # PR curve from flattened valid pixels
    v_all = np.concatenate([v.ravel() for v in val_out["valid_chunks"]])
    t_all = np.concatenate([t.ravel() for t in val_out["true_chunks"]])
    p_all = np.concatenate([p.ravel() for p in val_out["prob_chunks"]])
    yt = t_all[v_all.astype(bool)].astype(np.uint8)
    yp = p_all[v_all.astype(bool)].astype(np.float32)
    pr_p, pr_r, _ = precision_recall_curve(yt, yp)

    curve = val_out["threshold_curve"]
    best_dice_thr = max(curve, key=lambda c: c["dice"])
    best_iou_thr = max(curve, key=lambda c: c["iou"])
    # F1-style operating point on curve (already dice = F1 here)
    save_curves(curve, pr_p, pr_r, out_dir / "plots")

    gallery_plan = pick_gallery_samples(per_sample, val_ds)
    id_to_idx = {val_ds.pairs[i].sample_id: i for i in range(len(val_ds))}
    gallery_dir = out_dir / "gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    for category, ids in gallery_plan.items():
        for sid in ids:
            idx = id_to_idx.get(sid)
            if idx is None:
                continue
            item = val_ds[idx]
            with torch.no_grad():
                logits = model(item["image"].unsqueeze(0).to(device))
                prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            img = item["image"][0].numpy()
            save_gallery(
                prob,
                item["mask"][0].numpy(),
                item["valid"][0].numpy(),
                img,
                gallery_dir / f"{category}_{sid}.png",
                f"{category} sample {sid}",
            )

    # FP/FN examples at default threshold for dedicated panel
    fn_ids = gallery_plan["missed_oil"][:2]
    fp_ids = gallery_plan["false_positive"][:2]
    for sid in fn_ids + fp_ids:
        idx = id_to_idx[sid]
        item = val_ds[idx]
        with torch.no_grad():
            prob = torch.sigmoid(model(item["image"].unsqueeze(0).to(device)))[0, 0].cpu().numpy()
        save_gallery(
            prob,
            item["mask"][0].numpy(),
            item["valid"][0].numpy(),
            item["image"][0].numpy(),
            out_dir / "plots" / f"error_{sid}.png",
            f"error sample {sid}",
        )

    events_path = EXP_DIR / "thermal_events.jsonl"
    thermal = audit_thermal(events_path)
    tr_path = EXP_DIR / "training_result.json"
    watcher = json.loads(tr_path.read_text(encoding="utf-8")).get("watcher_stats", {}) if tr_path.is_file() else {}

    summary = {
        "phase": "0.10",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mask_policy_version": MASK_POLICY_VERSION,
        "evaluation_scope": "PATCH_LEVEL_SOS_VALIDATION",
        "preservation": preservation,
        "checkpoint_best_meta": meta_best,
        "epoch8_weights_available": preservation["epoch8_checkpoint_available"],
        "epoch8_comparison_performed": False,
        "reaudit_val_at_0.5": val_out["metrics_at_0.5"],
        "training_result_epoch3_at_0.5": {
            "dice": 0.7822075319745035,
            "iou": 0.6423159549038423,
            "precision": 0.7190422007361751,
            "recall": 0.8575393513327821,
            "pr_auc": 0.8523561601924909,
        },
        "threshold_analysis": {
            "default_threshold": 0.5,
            "best_dice_on_curve": best_dice_thr,
            "best_iou_on_curve": best_iou_thr,
            "curve_path": str(out_dir / "plots" / "threshold_curves.png"),
            "n_thresholds": len(curve),
        },
        "gallery": {k: list(v) for k, v in gallery_plan.items()},
        "thermal_audit": {**thermal, "training_result_watcher_stats": watcher},
        "recommendations_note": "Threshold choice is validation-only; no locked test used.",
    }
    (out_dir / "phase010_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "threshold_curve.csv").open("w", encoding="utf-8") as f:
        if curve:
            keys = list(curve[0].keys())
            f.write(",".join(keys) + "\n")
            for row in curve:
                f.write(",".join(str(row[k]) for k in keys) + "\n")

    print(json.dumps({"out_dir": str(out_dir), "metrics_at_0.5": val_out["metrics_at_0.5"], "epoch8_available": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
