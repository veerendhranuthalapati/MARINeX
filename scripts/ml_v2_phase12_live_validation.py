"""
Phase 0.12 — Live inference validation through running MARINeX API.

Primary path: HTTP POST /api/v1/ml/sos-vv/experimental/infer (no direct model for metrics).
Direct model used only for API-vs-local numerical parity check.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.sos.sentinel_vv import (
    MASK_POLICY_VERSION,
    load_sos_pairs,
    preprocess_mask_array,
)
from ml.evaluation.metrics import confusion_counts_masked, pixel_metrics_from_counts

OUT_DIR = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase012_inference_validation"
EXPECTED_CKPT_SHA = "b7e0c4c86f512795bb9c7095b6aa5eceecf6dbafbce608a06e9f4c3e755ee468"
DEFAULT_API = "http://127.0.0.1:8000/api/v1"
THRESHOLDS = [0.35, 0.45, 0.50, 0.55, 0.65]

# Curated val patches (Phase 0.10 error analysis); verified against training_manifest val split.
SAMPLE_PLAN: List[Tuple[str, str]] = [
    ("0", "correct_oil_large"),
    ("101", "correct_oil"),
    ("10", "correct_oil_small"),
    ("661", "missed_oil"),
    ("217", "missed_oil"),
    ("705", "false_positive"),
    ("261", "false_positive"),
    ("620", "difficult_boundary"),
    ("198", "difficult_boundary_ambiguous"),
    ("107", "empty_or_negative"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_val_ids() -> set[str]:
    mf = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "training_manifest.json"
    data = json.loads(mf.read_text(encoding="utf-8"))
    return {str(x["sample_id"]) for x in data["val"]}


def pair_by_id(sample_id: str):
    for p in load_sos_pairs("val"):
        if p.sample_id == sample_id:
            return p
    return None


def patch_stats(sample_id: str) -> Dict[str, Any]:
    p = pair_by_id(sample_id)
    if not p:
        return {}
    raw_m = np.array(Image.open(p.mask_path))
    target, valid = preprocess_mask_array(raw_m)
    v = valid.astype(bool)
    fg = float(target[v].mean()) if v.any() else 0.0
    return {
        "image_path": str(p.image_path),
        "mask_path": str(p.mask_path),
        "valid_pixel_fraction": float(valid.mean()),
        "ambiguous_pixel_fraction": float(1.0 - valid.mean()),
        "foreground_prevalence_on_valid": fg,
    }


def decode_prob_map(payload: Dict[str, Any]) -> np.ndarray:
    shape = payload["shape"]
    raw = base64.b64decode(payload["data_base64"])
    return np.frombuffer(raw, dtype=np.float32).reshape(shape)


def decode_mask_png(b64: str) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    return (np.array(img.convert("L")) >= 128).astype(np.uint8)


def metrics_for_sample(
    sample_id: str,
    prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    p = pair_by_id(sample_id)
    raw_m = np.array(Image.open(p.mask_path))
    target, valid = preprocess_mask_array(raw_m)
    pred = (prob >= threshold).astype(np.float32)
    c = confusion_counts_masked(target, pred, valid)
    m = pixel_metrics_from_counts(float(c["tp"]), float(c["fp"]), float(c["fn"]), float(c["tn"]))
    return {
        **m,
        "valid_pixels": int(valid.sum()),
        "valid_pixel_fraction": float(valid.mean()),
        "ambiguous_pixels": int((1 - valid).sum()),
    }


def api_infer(
    base_url: str,
    png_path: Path,
    *,
    threshold: float = 0.50,
    force_cpu: bool = True,
    include_probability_map: bool = True,
) -> Tuple[Dict[str, Any], float]:
    url = f"{base_url}/ml/sos-vv/experimental/infer"
    t0 = time.perf_counter()
    with png_path.open("rb") as fh:
        r = requests.post(
            url,
            params={
                "threshold": threshold,
                "force_cpu": force_cpu,
                "include_visualization": True,
                "include_probability_map": include_probability_map,
            },
            files={"file": (png_path.name, fh, "image/png")},
            timeout=120,
        )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    r.raise_for_status()
    return r.json(), wall_ms


def save_gallery_row(
    sample_id: str,
    category: str,
    api_resp: Dict[str, Any],
    prob: np.ndarray,
    out_dir: Path,
) -> Path:
    p = pair_by_id(sample_id)
    im = np.array(Image.open(p.image_path))
    if im.ndim == 3:
        im = im[:, :, 0]
    raw_m = np.array(Image.open(p.mask_path))
    target, valid = preprocess_mask_array(raw_m)
    gt_disp = (target * valid).astype(np.float32)
    pred = (prob >= api_resp["threshold"]).astype(np.uint8)
    overlay = np.stack([im / 255.0] * 3, axis=-1)
    overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.4, 0, 1)
    overlay[..., 2] = np.clip(overlay[..., 2] + gt_disp * 0.4, 0, 1)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("matplotlib required for gallery") from e

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
    ax[0].imshow(im, cmap="gray")
    ax[0].set_title("SAR (VV)")
    ax[1].imshow(gt_disp, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("GT (valid)")
    ax[2].imshow(pred * valid, cmap="gray", vmin=0, vmax=1)
    ax[2].set_title(f"Pred @ {api_resp['threshold']:.2f}")
    ax[3].imshow(overlay)
    ax[3].set_title("Overlay")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{sample_id} — {category}", fontsize=10)
    fig.tight_layout()
    path = out_dir / "gallery" / f"{sample_id}_{category}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def direct_prob(sample_id: str, threshold: float = 0.5) -> np.ndarray:
    import torch
    from ml.inference.sos_vv import default_checkpoint_path, load_sos_vv_model, predict_sos_vv_patch

    p = pair_by_id(sample_id)
    raw = np.array(Image.open(p.image_path))
    ckpt = default_checkpoint_path(ROOT)
    model, _ = load_sos_vv_model(ckpt, device=torch.device("cpu"))
    out = predict_sos_vv_patch(model, raw, threshold=threshold, device=torch.device("cpu"))
    return out["probability_map"]


def verify_app(base_url: str) -> Dict[str, Any]:
    health = requests.get(f"{base_url}/health", timeout=30)
    health.raise_for_status()
    info = requests.get(f"{base_url}/ml/sos-vv/experimental/info", timeout=60)
    info.raise_for_status()
    card = requests.get(f"{base_url}/ml/card", timeout=30)
    card.raise_for_status()
    data = info.json()
    ckpt = ROOT / "experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt"
    disk_sha = sha256_file(ckpt) if ckpt.is_file() else None
    return {
        "health_status": health.status_code,
        "api_sha256": data.get("checkpoint_sha256"),
        "disk_sha256": disk_sha,
        "sha_match": data.get("checkpoint_sha256") == EXPECTED_CKPT_SHA and disk_sha == EXPECTED_CKPT_SHA,
        "model_id": data.get("model_id"),
        "production_model_unchanged": card.json().get("production_model", {}).get("model_name"),
        "frontend_route_detection": "http://127.0.0.1:5173/detection",
        "frontend_status_code": _probe_frontend(),
    }


def _probe_frontend() -> Optional[int]:
    try:
        r = requests.get("http://127.0.0.1:5173/detection", timeout=10)
        return r.status_code
    except Exception:
        return None


def qa_negative_cases(base_url: str, out: Dict[str, Any]) -> None:
    url = f"{base_url}/ml/sos-vv/experimental/infer"
    small = np.zeros((64, 64), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(small).save(buf, format="PNG")
    r = requests.post(url, params={"force_cpu": True}, files={"file": ("bad.png", buf.getvalue(), "image/png")})
    out["qa_invalid_size_status"] = r.status_code
    out["qa_invalid_size_detail"] = r.json().get("detail") if r.status_code >= 400 else None

    bad = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    bad[:, :, 1] = 0
    bad[:, :, 2] = 255
    buf2 = io.BytesIO()
    Image.fromarray(bad).save(buf2, format="PNG")
    r2 = requests.post(url, params={"force_cpu": True}, files={"file": ("rgb.png", buf2.getvalue(), "image/png")})
    out["qa_invalid_channels_status"] = r2.status_code


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    tp = fp = fn = tn = 0.0
    valid_px = 0.0
    for r in rows:
        tp += r["tp_pixels"]
        fp += r["fp_pixels"]
        fn += r["fn_pixels"]
        tn += r["tn_pixels"]
        valid_px += r["valid_pixels"]
    return {
        **pixel_metrics_from_counts(tp, fp, fn, tn),
        "valid_pixels_total": int(valid_px),
        "n_samples": len(rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default=DEFAULT_API)
    ap.add_argument("--force-cpu", action="store_true", default=True)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_ids = load_manifest_val_ids()
    for sid, _ in SAMPLE_PLAN:
        if sid not in val_ids:
            raise SystemExit(f"sample {sid} not in validation manifest")

    app_verify = verify_app(args.api_base)
    if not app_verify.get("sha_match"):
        raise SystemExit("checkpoint SHA256 mismatch on disk vs API")

    # Warm model (loads checkpoint)
    t_load0 = time.perf_counter()
    requests.get(f"{args.api_base}/ml/sos-vv/experimental/info", timeout=120).raise_for_status()
    model_load_s = time.perf_counter() - t_load0

    per_image: List[Dict[str, Any]] = []
    wall_times: List[float] = []
    api_times: List[float] = []
    parity_max_diff: List[float] = []

    for sample_id, category in SAMPLE_PLAN:
        stats = patch_stats(sample_id)
        p = pair_by_id(sample_id)
        resp, wall_ms = api_infer(
            args.api_base,
            p.image_path,
            threshold=0.50,
            force_cpu=args.force_cpu,
            include_probability_map=True,
        )
        prob_api = decode_prob_map(resp["probability_map"])
        api_times.append(float(resp["processing_duration_ms"]))
        wall_times.append(wall_ms)
        met = metrics_for_sample(sample_id, prob_api, 0.50)
        prob_direct = direct_prob(sample_id)
        max_diff = float(np.max(np.abs(prob_api - prob_direct)))
        parity_max_diff.append(max_diff)

        viz_path = save_gallery_row(sample_id, category, resp, prob_api, OUT_DIR)
        if resp.get("visualization"):
            vdir = OUT_DIR / "api_visualizations" / sample_id
            vdir.mkdir(parents=True, exist_ok=True)
            for key in resp["visualization"]:
                with (vdir / f"{key}.png").open("wb") as f:
                    f.write(base64.b64decode(resp["visualization"][key]))

        per_image.append(
            {
                "sample_id": sample_id,
                "category": category,
                **stats,
                "threshold": 0.50,
                "metrics": met,
                "api_processing_ms": resp["processing_duration_ms"],
                "wall_ms": wall_ms,
                "api_vs_direct_max_abs_diff": max_diff,
                "gallery_path": str(viz_path.relative_to(ROOT)),
            }
        )

    threshold_rows: List[Dict[str, Any]] = []
    agg_by_thr: Dict[str, Any] = {}
    for thr in THRESHOLDS:
        thr_metrics = []
        for sample_id, category in SAMPLE_PLAN:
            p = pair_by_id(sample_id)
            resp, _ = api_infer(
                args.api_base,
                p.image_path,
                threshold=thr,
                force_cpu=args.force_cpu,
                include_probability_map=True,
            )
            prob = decode_prob_map(resp["probability_map"])
            m = metrics_for_sample(sample_id, prob, thr)
            thr_metrics.append(m)
            threshold_rows.append({"sample_id": sample_id, "threshold": thr, **m})
        agg_by_thr[str(thr)] = aggregate_metrics(thr_metrics)

    qa: Dict[str, Any] = {}
    qa_negative_cases(args.api_base, qa)

    summary = {
        "phase": "0.12",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mask_policy_version": MASK_POLICY_VERSION,
        "scope_note": "Patch-level SOS validation only (10 held-out val patches). Not a new benchmark.",
        "checkpoint_verification": app_verify,
        "sample_plan": [{"sample_id": s, "category": c, **patch_stats(s)} for s, c in SAMPLE_PLAN],
        "per_image_default_threshold": per_image,
        "aggregate_at_0_50": aggregate_metrics([r["metrics"] for r in per_image]),
        "threshold_analysis": agg_by_thr,
        "threshold_per_image": threshold_rows,
        "api_vs_direct": {
            "max_abs_diff_per_sample": dict(zip([s for s, _ in SAMPLE_PLAN], parity_max_diff)),
            "max_abs_diff_overall": max(parity_max_diff),
            "tolerance": 1e-5,
            "within_tolerance": max(parity_max_diff) < 1e-5,
        },
        "performance": {
            "model_info_roundtrip_s": model_load_s,
            "api_processing_ms_mean": statistics.mean(api_times),
            "api_processing_ms_median": statistics.median(api_times),
            "wall_ms_mean": statistics.mean(wall_times),
            "wall_ms_median": statistics.median(wall_times),
            "force_cpu": args.force_cpu,
        },
        "frontend_qa": {
            **qa,
            "detection_page_status": app_verify.get("frontend_status_code"),
            "experimental_panel": "Detection → SOS VV-only U-Net (EXPERIMENTAL)",
            "notes": [
                "Threshold slider wired to API query param threshold",
                "Upload accepts PNG; 256x256 enforced server-side",
                "Overlay and heatmap from API visualization payloads",
            ],
        },
    }

    (OUT_DIR / "phase012_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_DIR / "threshold_comparison.csv").open("w", encoding="utf-8") as f:
        f.write("threshold,precision,recall,dice,iou,false_positive_rate,false_negative_rate\n")
        for thr, agg in agg_by_thr.items():
            f.write(
                f"{thr},{agg['precision']},{agg['recall']},{agg['dice']},{agg['iou']},"
                f"{agg['false_positive_rate']},{agg['false_negative_rate']}\n"
            )

    print(json.dumps({"out_dir": str(OUT_DIR), "sha_ok": app_verify["sha_match"], "aggregate": summary["aggregate_at_0_50"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
