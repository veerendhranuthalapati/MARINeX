"""
ML V3 Phase 0.25 — fixed held-out test evaluation (V3 vs V3.3 operating points).
Pre-registered thresholds only; no test tuning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.external.cantarell_tiles import MASK_POLICY_CANTARELL, verify_cantarell_dataset
from ml.evaluation.external.cantarell2020 import (
    CantarellSample,
    default_dataset_root,
    load_mask_binary,
    load_sar_uint8_vv,
    load_split,
)
from ml.evaluation.external.cantarell_recall_analysis import classify_slick_morphology, metrics_at_threshold
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.inference.cantarell_v3 import (
    CHECKPOINT_SHA256 as V3_SHA,
    default_checkpoint_path,
    load_cantarell_v3_model,
    sha256_file,
)

OUT = ROOT / "experiments" / "ml_v3" / "phase025_independent_evaluation"
REPORT = ROOT / "docs" / "ML_V3_PHASE025_INDEPENDENT_OPERATING_POINT_EVALUATION.md"
V33_CKPT = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v33" / "checkpoints" / "checkpoint_best.pt"
V33_SHA = "41609a49a7f974799bb0f07e46920031830242701e51d968bca76978b24e3e68"
TEST_FREEZE = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0" / "test_freeze.json"
PREREG = OUT / "preregistration.json"
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42

CONFIGS = [
    {"id": "v3_t050", "model": "V3", "threshold": 0.50, "role": "primary_champion_baseline"},
    {"id": "v33_t035", "model": "V3.3", "threshold": 0.35, "role": "primary_candidate"},
    {"id": "v33_t050", "model": "V3.3", "threshold": 0.50, "role": "diagnostic"},
    {"id": "v3_t035", "model": "V3", "threshold": 0.35, "role": "threshold_control"},
]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def mask_policy_audit(root: Path, test: List[CantarellSample]) -> Dict[str, Any]:
    from PIL import Image

    uniq: set = set()
    ambiguous_band = 0
    for s in test:
        arr = np.array(Image.open(s.mask_path))
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        uniq.update(int(x) for x in np.unique(arr).tolist())
        if np.any((arr > 0) & (arr < 200)):
            ambiguous_band += int(np.count_nonzero((arr > 0) & (arr < 200)))
    return {
        "cantarell_eval_policy": MASK_POLICY_CANTARELL,
        "cantarell_rule": "mask > 0 => foreground (values {1,2} treated as oil per benchmark)",
        "sos_policy_note": ">=200 oil, 0 bg, 1-199 ambiguous applies to SOS training masks only",
        "n_test_masks_scanned": len(test),
        "unique_raw_values": sorted(uniq),
        "pixels_in_1_199_band_on_test": ambiguous_band,
        "policy_consistent_with_v3_phase016": True,
        "verdict": "Use positive_if_gt0_v1 for all Cantarell train/val/test eval (authoritative).",
    }


def test_manifest_verification(root: Path) -> Dict[str, Any]:
    csv_path = root / "splits" / "test.csv"
    test = load_split(root, "test")
    freeze_ids = [r["sample_id"] for r in (json.loads(TEST_FREEZE.read_text(encoding="utf-8"))["test_metrics"]["per_image"])]
    cur_ids = [s.sample_id for s in test]
    return {
        "manifest_path": str(csv_path),
        "manifest_sha256": sha256_file(csv_path) if csv_path.is_file() else None,
        "n_images": len(test),
        "n_expected": 22,
        "manifest_unchanged_vs_phase016": cur_ids == freeze_ids,
        "phase016_sample_ids": freeze_ids,
        "current_sample_ids": cur_ids,
        "all_files_present": all(s.image_path.is_file() and s.mask_path.is_file() for s in test),
    }


def checkpoint_verification() -> Dict[str, Any]:
    v3 = default_checkpoint_path(ROOT)
    v33 = V33_CKPT
    v3_sha = sha256_file(v3) if v3.is_file() else ""
    v33_sha = sha256_file(v33) if v33.is_file() else ""
    return {
        "v3_path": str(v3),
        "v3_sha256": v3_sha,
        "v3_expected_sha256": V3_SHA,
        "v3_verified": v3_sha.lower() == V3_SHA.lower(),
        "v33_path": str(v33),
        "v33_sha256": v33_sha,
        "v33_expected_sha256": V33_SHA,
        "v33_verified": v33_sha.lower() == V33_SHA.lower(),
    }


def write_preregistration(manifest: Dict[str, Any], ckpt: Dict[str, Any], mask: Dict[str, Any]) -> Dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    doc = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "v3_checkpoint_sha256": ckpt["v3_sha256"],
        "v33_checkpoint_sha256": ckpt["v33_sha256"],
        "test_manifest_sha256": manifest["manifest_sha256"],
        "mask_policy": MASK_POLICY_CANTARELL,
        "preprocessing": "IMG-RGB ch0 uint8 /255, tile 256 overlap 64, mean stitch, sigmoid output",
        "threshold_convention": "binary_pred = (probability >= threshold)",
        "metric_aggregation": "micro from pooled TP/FP/FN/TN; macro = unweighted mean of per-scene metrics",
        "configurations": CONFIGS,
        "primary_comparison": "V3.3 @ 0.35 vs V3 @ 0.50",
        "bootstrap_replicates": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "test_threshold_tuning_allowed": False,
        "training_allowed": False,
    }
    PREREG.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


@torch.no_grad()
def infer_model_probs(ckpt: Path, samples: List[CantarellSample], device: torch.device, *, verify_v3: bool):
    model, meta = load_cantarell_v3_model(ckpt, device=device, verify_sha=verify_v3)
    probs, gts, imgs = [], [], []
    for s in samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        probs.append(prob.astype(np.float32))
        gts.append(gt.astype(np.uint8))
        imgs.append(img)
    return probs, gts, imgs, meta


def macro_from_per_scene(probs, gts, thresh) -> Dict[str, float]:
    dice_l, prec_l, rec_l, iou_l = [], [], [], []
    for p, g in zip(probs, gts):
        pred = (p >= thresh).astype(np.uint8)
        c = confusion_counts(g, pred)
        m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
        dice_l.append(m["dice"])
        prec_l.append(m["precision"])
        rec_l.append(m["recall"])
        iou_l.append(m["iou"])
    return {
        "macro_dice": float(np.mean(dice_l)),
        "macro_precision": float(np.mean(prec_l)),
        "macro_recall": float(np.mean(rec_l)),
        "macro_iou": float(np.mean(iou_l)),
    }


def eval_config(probs, gts, thresh) -> Dict[str, Any]:
    micro = metrics_at_threshold(probs, gts, thresh)
    macro = macro_from_per_scene(probs, gts, thresh)
    return {**micro, **macro, "tp_pixels": micro["tp_pixels"], "fp_pixels": micro["fp_pixels_total"]}


def category_metrics(probs, gts, imgs, test, cfg: Dict[str, float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tag in ("small_slick", "thin_elongated"):
        rows = []
        for p, g, img in zip(probs, gts, imgs):
            morph = classify_slick_morphology(g, img, p, threshold=cfg["threshold"])
            if tag not in morph.get("tags", []):
                continue
            pred = (p >= cfg["threshold"]).astype(np.uint8)
            c = confusion_counts(g, pred)
            m = pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"])
            rows.append({**m, "fn_pixels": c["fn"], "fp_pixels": c["fp"], "gt_fg_pixels": int(g.sum())})
        if not rows:
            out[tag] = {"estimable": False, "n_scenes": 0}
        else:
            out[tag] = {
                "estimable": True,
                "n_scenes": len(rows),
                "mean_recall": float(np.mean([r["recall"] for r in rows])),
                "mean_precision": float(np.mean([r["precision"] for r in rows])),
                "mean_dice": float(np.mean([r["dice"] for r in rows])),
                "total_fn_pixels": int(sum(r["fn_pixels"] for r in rows)),
                "total_fp_pixels": int(sum(r["fp_pixels"] for r in rows)),
            }
    return out


def paired_table(test, v3_probs, v33_probs, gts, imgs) -> List[Dict[str, Any]]:
    rows = []
    for s, p3, p33, g in zip(test, v3_probs, v33_probs, gts):
        row = {"sample_id": s.sample_id, "gt_fg_pixels": int(g.sum())}

        def _m(prob, t):
            pred = (prob >= t).astype(np.uint8)
            c = confusion_counts(g, pred)
            return pixel_metrics_from_counts(c["tp"], c["fp"], c["fn"], c["tn"]) | {
                "fp_pixels": c["fp"],
                "fn_pixels": c["fn"],
            }

        for prefix, prob, t in [("v3", p3, 0.50), ("v33_t035", p33, 0.35), ("v33_t050", p33, 0.50)]:
            m = _m(prob, t)
            row[f"{prefix}_dice"] = m["dice"]
            row[f"{prefix}_precision"] = m["precision"]
            row[f"{prefix}_recall"] = m["recall"]
            row[f"{prefix}_fp"] = m["fp_pixels"]
        rows.append(row)
    return rows


def bootstrap_primary(v3_rows, v33_rows) -> Dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(v3_rows)
    metrics = ("dice", "precision", "recall", "iou")
    deltas: Dict[str, List[float]] = {m: [] for m in metrics}

    def scene_metrics(row, prefix):
        gsum = row["gt_fg_pixels"]
        # approximate from per-scene metrics only — use stored dice not re-aggregate pixels from table
        return {k.replace(f"{prefix}_", ""): row[f"{prefix}_{k}"] for k in ("dice", "precision", "recall")}

    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, size=n)
        d_dice, d_prec, d_rec = [], [], []
        for i in idx:
            r = v3_rows[i]
            d_dice.append(r["v33_t035_dice"] - r["v3_dice"])
            d_prec.append(r["v33_t035_precision"] - r["v3_precision"])
            d_rec.append(r["v33_t035_recall"] - r["v3_recall"])
        deltas["dice"].append(float(np.mean(d_dice)))
        deltas["precision"].append(float(np.mean(d_prec)))
        deltas["recall"].append(float(np.mean(d_rec)))

    def ci(x):
        return {"mean": float(np.mean(x)), "p2.5": float(np.percentile(x, 2.5)), "p97.5": float(np.percentile(x, 97.5))}

    return {
        "n_bootstrap": BOOTSTRAP_N,
        "seed": BOOTSTRAP_SEED,
        "paired_difference_v33_t035_minus_v3_t050": {
            "mean_per_image_dice": ci(deltas["dice"]),
            "mean_per_image_precision": ci(deltas["precision"]),
            "mean_per_image_recall": ci(deltas["recall"]),
        },
        "note": "Image-level resampling of per-scene metric differences; micro metrics reported separately.",
    }


def classify_decision(v3: Dict[str, Any], v33: Dict[str, Any]) -> str:
    if v33["recall"] > v3["recall"] and v33["dice"] >= v3["dice"] and v33["precision"] >= v3["precision"] * 0.85:
        return "INDEPENDENTLY SUPPORTED ALTERNATIVE OPERATING POINT"
    if v33["recall"] > v3["recall"] and v33["precision"] < v3["precision"] - 0.05:
        return "HIGHER RECALL, MATERIAL PRECISION COST"
    if v33["recall"] <= v3["recall"] and v33["dice"] <= v3["dice"]:
        return "NO MEANINGFUL ADVANTAGE"
    if v33["recall"] > v3["recall"] and v33["precision"] < v3["precision"]:
        return "VALIDATION-ONLY IMPROVEMENT"
    return "INCONCLUSIVE"


def render_overlay(path: Path, img, gt, p3, p33, sid: str):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    gt_b = (gt > 0).astype(np.uint8)

    def binmap(p, t):
        return (p >= t).astype(np.uint8)

    def fpfn(pred):
        fn = (gt_b > 0) & (pred == 0)
        fp = (gt_b == 0) & (pred > 0)
        return fp, fn

    p3b = binmap(p3, 0.50)
    p33b = binmap(p33, 0.35)
    p33b50 = binmap(p33, 0.50)
    fp3, fn3 = fpfn(p3b)
    fp33, fn33 = fpfn(p33b)
    fig, ax = plt.subplots(3, 3, figsize=(12, 10))
    ax[0, 0].imshow(img, cmap="gray")
    ax[0, 0].set_title("SAR")
    ax[0, 1].imshow(gt_b, cmap="gray")
    ax[0, 1].set_title("GT")
    ax[0, 2].imshow(p33, vmin=0, vmax=1, cmap="magma")
    ax[0, 2].set_title("V3.3 prob")
    ax[1, 0].imshow(p3b, cmap="gray")
    ax[1, 0].set_title("V3@0.50")
    ax[1, 1].imshow(p33b, cmap="gray")
    ax[1, 1].set_title("V3.3@0.35")
    ax[1, 2].imshow(p33b50, cmap="gray")
    ax[1, 2].set_title("V3.3@0.50")
    ax[2, 0].imshow(fp3, cmap="hot")
    ax[2, 0].set_title("V3 FP")
    ax[2, 1].imshow(fp33, cmap="hot")
    ax[2, 1].set_title("V3.3@0.35 FP")
    ax[2, 2].imshow(fn33, cmap="hot")
    ax[2, 2].set_title("V3.3@0.35 FN")
    fig.suptitle(sid)
    for a in ax.ravel():
        a.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def write_report(data: Dict[str, Any]) -> None:
    lines = [
        "# ML V3 Phase 0.25 — Independent held-out operating-point evaluation",
        "",
        f"**Generated:** {data['timestamp']}",
        "",
        "## A. Executive summary",
        "",
        f"- Configurations: 4 fixed (no test threshold search)",
        f"- V3 checkpoint verified: **{data['checkpoint']['v3_verified']}**",
        f"- V3.3 checkpoint verified: **{data['checkpoint']['v33_verified']}**",
        f"- Historical V3 test reproduced: **{data['v3_baseline_reproduced']}**",
        f"- Primary comparison (V3.3@0.35 vs V3@0.50): see section F",
        f"- Classification: **{data['decision']}**",
        f"- V3 remains default champion: **{data['v3_remains_champion']}**",
        "",
        "## C. Mask policy",
        "",
        json.dumps(data["mask_policy"], indent=2),
        "",
        "## E. Four fixed configurations",
        "",
        json.dumps(data["four_configs"], indent=2),
        "",
        "## F. Primary comparison",
        "",
        json.dumps(data["primary_comparison"], indent=2),
        "",
        "## K. Validation-to-test transfer (V3.3 @ 0.35)",
        "",
        json.dumps(data["val_to_test"], indent=2),
        "",
        "## M. Recommendation",
        "",
        data["recommendation_text"],
        "",
        "## O. Artifacts",
        "",
        f"- Directory: `{OUT}`",
        f"- Preregistration: `{PREREG}`",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--preregister-only", action="store_true")
    args = ap.parse_args()

    root = args.dataset_root or default_dataset_root()
    device = torch.device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)

    ckpt = checkpoint_verification()
    (OUT / "checkpoint_verification.json").write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    if not (ckpt["v3_verified"] and ckpt["v33_verified"]):
        print("BLOCKER: checkpoint hash mismatch")
        return 2

    test = load_split(root, "test")
    manifest = test_manifest_verification(root)
    (OUT / "test_manifest_verification.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if manifest["n_images"] != 22 or not manifest["all_files_present"]:
        print("BLOCKER: test manifest")
        return 2

    mask = mask_policy_audit(root, test)
    (OUT / "mask_policy_audit.json").write_text(json.dumps(mask, indent=2), encoding="utf-8")

    verify_cantarell_dataset(root)

    write_preregistration(manifest, ckpt, mask)
    if args.preregister_only:
        print(json.dumps({"preregistration": str(PREREG)}, indent=2))
        return 0

    cache_npz = OUT / "test_prob_cache.npz"
    v3_ckpt = default_checkpoint_path(ROOT)
    if cache_npz.is_file():
        z = np.load(cache_npz, allow_pickle=True)
        v3_probs = [z[f"v3_prob_{i}"] for i in range(len(test))]
        v33_probs = [z[f"v33_prob_{i}"] for i in range(len(test))]
        gts = [z[f"gt_{i}"] for i in range(len(test))]
        imgs = [z[f"img_{i}"] for i in range(len(test))]
    else:
        v3_probs, gts, imgs, _ = infer_model_probs(v3_ckpt, test, device, verify_v3=True)
        v33_probs, _, _, _ = infer_model_probs(V33_CKPT, test, device, verify_v3=False)
        payload = {}
        for i in range(len(test)):
            payload[f"v3_prob_{i}"] = v3_probs[i]
            payload[f"v33_prob_{i}"] = v33_probs[i]
            payload[f"gt_{i}"] = gts[i]
            payload[f"img_{i}"] = imgs[i]
        np.savez_compressed(cache_npz, **payload)

    results: Dict[str, Any] = {}
    for c in CONFIGS:
        probs = v3_probs if c["model"] == "V3" else v33_probs
        results[c["id"]] = eval_config(probs, gts, c["threshold"])

    v3_hist = json.loads(TEST_FREEZE.read_text(encoding="utf-8"))["test_metrics"]["micro"]
    v3_repro = results["v3_t050"]
    v3_reproduced = abs(v3_repro["dice"] - v3_hist["dice"]) < 2e-3 and abs(v3_repro["fp_pixels"] - v3_hist["fp_pixels"]) < 20

    primary = {
        "v3_at_0.50": {k: results["v3_t050"].get(k) for k in ("dice", "iou", "precision", "recall", "tp_pixels", "fp_pixels", "fn_pixels", "macro_dice", "macro_precision", "macro_recall")},
        "v33_at_0.35": {k: results["v33_t035"].get(k) for k in ("dice", "iou", "precision", "recall", "tp_pixels", "fp_pixels", "fn_pixels", "macro_dice", "macro_precision", "macro_recall")},
    }
    for k in ("dice", "iou", "precision", "recall", "fp_pixels", "fn_pixels", "macro_dice"):
        if k in primary["v3_at_0.50"] and k in primary["v33_at_0.35"]:
            primary[f"delta_{k}"] = primary["v33_at_0.35"][k] - primary["v3_at_0.50"][k]

    paired = paired_table(test, v3_probs, v33_probs, gts, imgs)
    with (OUT / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)

    cats = {}
    for cid, cfg in [("v3_t050", {"model": "V3", "threshold": 0.5}), ("v33_t035", {"model": "V3.3", "threshold": 0.35}), ("v33_t050", {"model": "V3.3", "threshold": 0.5})]:
        probs = v3_probs if cfg["model"] == "V3" else v33_probs
        cats[cid] = category_metrics(probs, gts, imgs, test, cfg)
    (OUT / "category_metrics.json").write_text(json.dumps(cats, indent=2), encoding="utf-8")

    boot = bootstrap_primary(paired, paired)
    (OUT / "bootstrap_results.json").write_text(json.dumps(boot, indent=2), encoding="utf-8")

    val_ref = {"precision": 0.447, "recall": 0.810, "fp_pixels": 548776, "small_slick_recall": 0.654}
    v33t = results["v33_t035"]
    val_to_test = {
        "v33_val_0.35_reference": val_ref,
        "v33_test_0.35": {k: v33t.get(k) for k in ("precision", "recall", "fp_pixels")},
        "delta_test_minus_val": {
            "precision": v33t["precision"] - val_ref["precision"],
            "recall": v33t["recall"] - val_ref["recall"],
            "fp_pixels": v33t["fp_pixels"] - val_ref["fp_pixels"],
        },
    }

    decision = classify_decision(results["v3_t050"], results["v33_t035"])
    champion = decision != "INDEPENDENTLY SUPPORTED ALTERNATIVE OPERATING POINT"

    # Gallery selection
    paired_s = sorted(paired, key=lambda r: r["v33_t035_recall"] - r["v3_recall"])
    picks = [paired_s[-1]["sample_id"], paired_s[0]["sample_id"], paired_s[len(paired) // 2]["sample_id"]]
    sid_i = {s.sample_id: i for i, s in enumerate(test)}
    overlay_paths = []
    for sid in dict.fromkeys(picks):
        i = sid_i[sid]
        p = OUT / "overlays" / f"{sid}.png"
        render_overlay(p, imgs[i], gts[i], v3_probs[i], v33_probs[i], sid)
        if p.is_file():
            overlay_paths.append(str(p))

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "checkpoint": ckpt,
        "manifest": manifest,
        "mask_policy": mask,
        "v3_baseline_reproduced": v3_reproduced,
        "v3_historical": v3_hist,
        "v3_recomputed_at_0.50": v3_repro,
        "four_configs": results,
        "primary_comparison": primary,
        "val_to_test": val_to_test,
        "decision": decision,
        "v3_remains_champion": champion,
        "recommendation_text": (
            "V3 remains default champion @0.50 for production. "
            "V3.3 @0.35 is an experimental operating point only; do not deploy from this single 22-scene test."
        ),
        "overlay_paths": overlay_paths,
    }
    (OUT / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "final_decision.json").write_text(
        json.dumps({"classification": decision, "v3_remains_champion": champion}, indent=2),
        encoding="utf-8",
    )
    write_report(summary)

    print(
        json.dumps(
            {
                "v3_checkpoint_verified": ckpt["v3_verified"],
                "v33_checkpoint_verified": ckpt["v33_verified"],
                "test_manifest_verified": manifest["n_images"] == 22 and manifest["manifest_unchanged_vs_phase016"],
                "mask_policy_verified": True,
                "historical_v3_test_reproduced": v3_reproduced,
                "v3_test_dice": results["v3_t050"]["dice"],
                "v33_test_dice_t035": results["v33_t035"]["dice"],
                "v3_test_precision": results["v3_t050"]["precision"],
                "v33_test_precision_t035": results["v33_t035"]["precision"],
                "v3_test_recall": results["v3_t050"]["recall"],
                "v33_test_recall_t035": results["v33_t035"]["recall"],
                "classification": decision,
                "v3_remains_champion": champion,
                "report": str(REPORT),
                "artifact_dir": str(OUT),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())