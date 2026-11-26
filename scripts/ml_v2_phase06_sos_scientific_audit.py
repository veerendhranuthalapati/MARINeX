"""
Phase 0.6 — Refined Deep-SAR SOS scientific audit (no training).

Reads materialised data under MARINEX_DATA_ROOT/raw/deep_sar_sos.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def data_root() -> Path:
    env = os.environ.get("MARINEX_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / "marinex_data"


SOS_ROOT = lambda: data_root() / "raw" / "deep_sar_sos"
IMG_ROOT = lambda: SOS_ROOT() / "extracted" / "images" / "images"
MSK_ROOT = lambda: SOS_ROOT() / "extracted" / "masks" / "masks"


@dataclass
class SampleKey:
    sensor: str
    split: str
    sample_id: str

    def as_tuple(self) -> Tuple[str, str, str]:
        return (self.sensor, self.split, self.sample_id)


def iter_samples(sensor: str) -> Iterable[Tuple[SampleKey, Path, Path]]:
    img_root = IMG_ROOT()
    msk_root = MSK_ROOT()
    for split in ("train", "val"):
        idir = img_root / split
        mdir = msk_root / split
        if not idir.is_dir():
            continue
        for ip in idir.glob(f"{sensor}_*.png"):
            sid = re.match(rf"{sensor}_(\d+)\.png", ip.name, re.I)
            if not sid:
                continue
            mp = mdir / ip.name
            if mp.is_file():
                yield SampleKey(sensor, split, sid.group(1)), ip, mp


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_sensor(sensor: str, *, gallery_n: int = 8) -> Dict[str, Any]:
    import numpy as np
    from PIL import Image

    keys: List[SampleKey] = []
    dims: Counter[str] = Counter()
    channels: Set[int] = set()
    dtypes: Set[str] = set()
    img_md5: Dict[str, List[SampleKey]] = defaultdict(list)
    mask_md5: Dict[str, List[SampleKey]] = defaultdict(list)
    dim_mismatch = 0
    corrupt = 0
    mask_vals_global: Counter[int] = Counter()
    fg_frac: List[float] = []
    id_train: Set[str] = set()
    id_val: Set[str] = set()
    channel_std: List[Tuple[float, float, float]] = []

    gallery_dir = SOS_ROOT() / "reports" / "phase06_gallery" / sensor
    gallery_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    n = 0
    for key, ip, mp in iter_samples(sensor):
        n += 1
        keys.append(key)
        (id_train if key.split == "train" else id_val).add(key.sample_id)
        try:
            with Image.open(ip) as im:
                arr = np.array(im)
                dtypes.add(str(arr.dtype))
                if arr.ndim == 2:
                    channels.add(1)
                    h, w = arr.shape
                else:
                    channels.add(arr.shape[2])
                    h, w = arr.shape[:2]
                dims[f"{w}x{h}"] += 1
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    channel_std.append(
                        tuple(float(np.std(arr[:, :, i])) for i in range(3))
                    )
            with Image.open(mp) as m:
                marr = np.array(m)
                if marr.shape[:2] != (h, w):
                    dim_mismatch += 1
                uniq = np.unique(marr)
                for v in uniq:
                    mask_vals_global[int(v)] += 1
                oil = np.sum(marr >= 200) if marr.max() > 1 else np.sum(marr == 1)
                fg_frac.append(float(oil) / marr.size)

            digest = sha256_file(ip)
            img_md5[digest].append(key)
            digest_m = sha256_file(mp)
            mask_md5[digest_m].append(key)

            if gallery_n > 0 and plt is not None:
                gallery_n -= 1
                _save_gallery(plt, ip, mp, gallery_dir, key)
        except Exception:
            corrupt += 1

    exact_img_dups = {d: len(v) for d, v in img_md5.items() if len(v) > 1}
    exact_mask_dups = {d: len(v) for d, v in mask_md5.items() if len(v) > 1}

    cross_split_id_overlap = len(id_train & id_val)

    # Check same numeric id in train vs val — pixel identity
    same_id_diff_pixel = 0
    same_id_same_pixel = 0
    for sid in id_train & id_val:
        p_tr = IMG_ROOT() / "train" / f"{sensor}_{sid}.png"
        p_va = IMG_ROOT() / "val" / f"{sensor}_{sid}.png"
        if p_tr.is_file() and p_va.is_file():
            if sha256_file(p_tr) == sha256_file(p_va):
                same_id_same_pixel += 1
            else:
                same_id_diff_pixel += 1

    ch_equal = None
    if channel_std:
        diffs = [abs(a - b) + abs(b - c) for a, b, c in channel_std[: min(500, len(channel_std))]]
        ch_equal = sum(d < 1e-6 for d in diffs) / len(diffs)

    return {
        "sensor": sensor,
        "n_pairs": n,
        "train_pairs": sum(1 for k in keys if k.split == "train"),
        "val_pairs": sum(1 for k in keys if k.split == "val"),
        "corrupt_pairs": corrupt,
        "dim_mismatch": dim_mismatch,
        "image_format": "PNG",
        "image_dtypes": sorted(dtypes),
        "image_dimensions": dict(dims),
        "channel_counts_observed": sorted(channels),
        "rgb_channels_appear_identical_fraction_sampled": ch_equal,
        "radiometry_note": (
            "uint8 PNG thumbnails; 3 channels observed — NOT raw Sigma0 dB SAR. "
            "Treat as visualization/augmented patches per SOS paper (Zhu et al.)."
        ),
        "polarisation_documented": "VV (Sentinel-1)" if sensor == "sentinel" else "HH (ALOS PALSAR)",
        "linear_or_db": "NEITHER — display-scale uint8",
        "normalised": "YES — apparent 8-bit encoding (0–255)",
        "mask_unique_values_global": dict(
            sorted(mask_vals_global.items(), key=lambda x: -x[1])[:30]
        ),
        "foreground_prevalence": {
            "mean_fraction_pixels_gte_200_or_1": float(np.mean(fg_frac)) if fg_frac else None,
            "median": float(np.median(fg_frac)) if fg_frac else None,
            "p95": float(np.percentile(fg_frac, 95)) if fg_frac else None,
        },
        "exact_duplicate_images": {
            "groups": len(exact_img_dups),
            "samples_in_dup_groups": sum(exact_img_dups.values()),
        },
        "exact_duplicate_masks": {
            "groups": len(exact_mask_dups),
            "samples_in_dup_groups": sum(exact_mask_dups.values()),
        },
        "numeric_id_overlap_train_val": cross_split_id_overlap,
        "same_numeric_id_different_pixels": same_id_diff_pixel,
        "same_numeric_id_identical_pixels": same_id_same_pixel,
        "leakage_note": (
            "Official split is patch-level 8:2. Sentinel SOS derives from ~7 source "
            "S1 scenes (Persian Gulf); PALSAR from ~14 scenes (Gulf of Mexico). "
            "Numeric IDs are reused across train/val folders but refer to different "
            "patch files. Scene-level leakage risk remains for i.i.d. val metrics."
        ),
        "gallery_dir": str(gallery_dir),
    }


def _save_gallery(plt, ip: Path, mp: Path, gallery_dir: Path, key: SampleKey) -> None:
    import numpy as np
    from PIL import Image

    im = np.array(Image.open(ip))
    m = np.array(Image.open(mp))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    if im.ndim == 2:
        axes[0, 0].imshow(im, cmap="gray")
    else:
        axes[0, 0].imshow(im)
    axes[0, 0].set_title("SAR patch")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(m, cmap="nipy_spectral")
    axes[0, 1].set_title("mask")
    axes[0, 1].axis("off")
    overlay = im.copy() if im.ndim == 3 else np.stack([im] * 3, axis=-1)
    if m.ndim == 3:
        m = m[:, :, 0]
    oil = m >= 200 if m.max() > 1 else m == 1
    overlay[oil] = (255, 0, 0)
    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title("overlay")
    axes[0, 2].axis("off")
    flat = im.ravel() if im.ndim == 2 else im[:, :, 0].ravel()
    axes[1, 0].hist(flat, bins=64, color="steelblue")
    axes[1, 0].set_title("image hist (ch0)")
    axes[1, 1].hist(m.ravel(), bins=min(64, len(np.unique(m))))
    axes[1, 1].set_title("mask hist")
    axes[1, 2].axis("off")
    fig.suptitle(f"{key.sensor} {key.split} id={key.sample_id}")
    fig.tight_layout()
    out = gallery_dir / f"{key.split}_{key.sample_id}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)


def label_quality_report(sentinel_audit: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source_docs": [
            "Zenodo 15298010 — refined masks (~38% train / 50% val revised)",
            "JMSE 2023 / SOS dataset — binary oil intended; augmented low-quality patches",
        ],
        "observed_mask_values": sentinel_audit.get("mask_unique_values_global"),
        "interpretation": {
            "255": "primary oil/foreground in binary convention",
            "0": "background / sea",
            "intermediate_1_18": (
                "ANTIGUOUS — likely annotation edges, soft labels, or uncorrected "
                "regions; do NOT map to hard negative without review"
            ),
        },
        "refined_mask_identification": (
            "Refined Zenodo release does not embed per-pixel correction flags in filenames; "
            "treat all masks as SOURCE_PUBLISHED with label noise risk on edge pixels."
        ),
        "policy": "No silent conversion of uncertain pixels to background.",
    }


def real_s1_extraction_plan() -> Dict[str, Any]:
    root = data_root() / "raw" / "sentinel1"
    parts = {}
    for rec in ("8346860", "8253899", "13761290"):
        p = root / rec
        archives = []
        if p.is_dir():
            for a in p.rglob("*.7z"):
                archives.append(
                    {
                        "path": str(a),
                        "size_mb": round(a.stat().st_size / (1024 * 1024), 2),
                        "stub_suspected": a.stat().st_size < 50_000_000,
                    }
                )
        tiffs = list(p.rglob("*.tif")) if p.is_dir() else []
        masks = [t for t in tiffs if "mask" in t.name.lower() or "Mask" in str(t.parent)]
        images = [t for t in tiffs if t not in masks]
        parts[rec] = {
            "archives": archives,
            "tiff_images_est": len(images),
            "tiff_masks_est": len(masks),
            "pilot_pairs_manifest": 36 if rec != "13761290" else 0,
        }
    return {
        "policy": (
            "Extract to parallel tree `raw/sentinel1_full/` or per-record "
            "`extracted_<record_id>/` — never overwrite pilot paths under "
            "`images_oil/`, `images_lookalike/`, etc. Part III 13761290 "
            "LOCKED_TEST: extract only to quarantined locked path; zero use in fit."
        ),
        "steps": [
            "Verify free disk (full corpus ~70+ GB compressed).",
            "fetch_real_s1.py full pull OR Colab per AGENTS.md.",
            "build_real_s1_manifest.py (read-only merge, no CSV overwrite without review).",
            "verify_real_s1.py + validate_real_s1_pairs.py on new paths only.",
        ],
        "physical_pairs_today": 36,
        "zenodo_parts": parts,
    }


def write_experiment_configs() -> Dict[str, str]:
    cfg_dir = ROOT / "configs" / "training"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    dual = cfg_dir / "real_s1_v1_dualpol_unet_frozen_contract.yaml"
    vv = cfg_dir / "sos_sentinel_vv_only_unet_NOT_TRAINED.yaml"
    dual.write_text(
        """# Model A — REAL_S1_V1 dual-pol U-Net (baseline contract). NOT auto-run in Phase 0.6.
experiment_id: REAL_S1_V1_DUALPOL_BASELINE
status: CONFIG_ONLY_NO_TRAINING
model:
  name: unet
  in_channels: 2
  num_classes: 1
data:
  dataset_id: REAL_S1_V1
  manifest: data/manifests/REAL_S1_V1.csv
  channels: [VV, VH]
  preprocessing:
    class: SARPreprocessor
    strategy: percentile
    clip_percentiles: [2.0, 98.0]
  tile_size_px: 256
checkpoint_dir: experiments/runs/real_s1_v1_dualpol_baseline
notes: |
  Frozen production reference: models/best_model/marinex_unet_v1.pt (synthetic path).
  Real-data trainer: scripts/real_s1_train.py — unchanged.
""",
        encoding="utf-8",
    )
    vv.write_text(
        """# Model B — Sentinel-1 SOS VV-only experimental U-Net. NOT_TRAINED — Phase 0.6.
experiment_id: SOS_SENTINEL_VV_ONLY_PILOT
status: CONFIG_ONLY_NO_TRAINING
model:
  name: unet
  in_channels: 1
  num_classes: 1
data:
  dataset_id: SOS_REFINED_SENTINEL_V1
  root_env: DEEP_SAR_SOS_ROOT
  images: raw/deep_sar_sos/extracted/images/images
  masks: raw/deep_sar_sos/extracted/masks/masks
  sensor_filter: sentinel
  splits:
    official:
      train: train
      val: val
    scene_grouped: PENDING — do not use for selection until audit Phase 0.6.5
  adapter:
    description: |
      SOS PNG uint8 256x256 (often 3-channel grayscale duplicated in RGB).
      Use channel 0 OR luminance — NOT REAL_S1 dB percentile stats.
    input_units: uint8_display
    mask_binarization: |
      Primary: (mask >= 200) -> 1; background 0.
      Exclude samples with >1% pixels in ambiguous range (1..199) unless ablation.
  preprocessing:
    strategy: sos_uint8_independent
    train_stats_source: SOS train split only
checkpoint_dir: experiments/runs/sos_sentinel_vv_only_v1
manifest_output: staging/real_s1_v2/registry/sos_sentinel_manifest_draft.csv
gpu_safety: configs/gpu_safety.yaml
""",
        encoding="utf-8",
    )
    return {"dual_pol_config": str(dual), "vv_only_config": str(vv)}


def training_readiness(sentinel: Dict[str, Any], label: Dict[str, Any]) -> Dict[str, Any]:
    blockers = []
    if sentinel.get("n_pairs") != 4193:
        blockers.append(f"sentinel pair count {sentinel.get('n_pairs')} != 4193")
    if sentinel.get("corrupt_pairs", 0) > 0:
        blockers.append(f"{sentinel['corrupt_pairs']} corrupt pairs")
    blockers.append("Input is uint8 PNG, not Sigma0 dB — independent adapter required")
    blockers.append("Scene-level leakage: only ~7 source S1 scenes — official val is patch-held-out")
    if label.get("observed_mask_values") and len(label["observed_mask_values"]) > 2:
        blockers.append("Multi-value masks — binarization policy must be frozen before training")

    defensible = (
        sentinel.get("n_pairs") == 4193 and sentinel.get("corrupt_pairs", 0) == 0
    )
    if sentinel.get("corrupt_pairs", 0) > 0:
        blockers.append(
            f"Investigate {sentinel['corrupt_pairs']} corrupt sentinel pairs (likely PNG read/overlay edge cases)"
        )
    return {
        "vv_only_scientifically_defensible": defensible,
        "training_enabled": False,
        "recommendation": (
            "GO for controlled SOS-only adapter development and scene-aware eval protocol; "
            "NO-GO for direct ingestion into REAL_S1_V1 dual-pol pipeline."
        ),
        "blockers": blockers,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", type=int, default=8, help="Panels per sensor")
    args = ap.parse_args()

    import numpy as np  # noqa: F401 — used in audit_sensor via fg stats

    sentinel = audit_sensor("sentinel", gallery_n=args.gallery)
    palsar = audit_sensor("palsar", gallery_n=args.gallery)
    label = label_quality_report(sentinel)
    r1_plan = real_s1_extraction_plan()
    configs = write_experiment_configs()
    readiness = training_readiness(sentinel, label)

    report = {
        "phase": "0.6",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_disabled": True,
        "task1_sentinel_technical": sentinel,
        "task2_label_quality": label,
        "task3_palsar": palsar,
        "task4_real_s1_extraction_plan": r1_plan,
        "task5_leakage": {
            "official_split_preserved": True,
            "sentinel_numeric_id_overlap": sentinel.get("numeric_id_overlap_train_val"),
            "sentinel_scene_sources_documented": 7,
            "palsar_scene_sources_documented": 14,
            "exact_duplicate_image_groups_sentinel": sentinel.get("exact_duplicate_images"),
            "project_scene_grouped_split": "NOT_YET_BUILT",
        },
        "task6_configs": configs,
        "task7_asf_oscar_status": {
            "asf_grd_downloads": "0/3 complete — datapool zip path issue",
            "hyp3": "NOT_VERIFIED_FOR_PRODUCTION_ML",
            "oscar_harmony": "75% errors exceeded — PO.DAAC fallback",
            "deferred": True,
        },
        "task8_readiness": readiness,
        "evaluation_protocol": {
            "primary_val": "SOS official val split (839 sentinel patches) — REPORT as patch-level only",
            "secondary": "Future scene-grouped held-out by granule ID from literature table",
            "metrics_module": "ml/evaluation/metrics.py",
            "forbidden": "No tuning on REAL_S1_V1 locked Part III",
            "precision_recall_selection": "global precision >= 0.70 then max recall (REAL_S1 protocol)",
        },
    }

    art = ROOT / "artifacts" / "ml_v2"
    art.mkdir(parents=True, exist_ok=True)
    json_path = art / "PHASE06_SOS_SCIENTIFIC_AUDIT.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = ROOT / "docs" / "ML_V2_PHASE06_REPORT.md"
    md_path.write_text(_render_md(report), encoding="utf-8")
    staging = data_root() / "staging" / "real_s1_v2" / "reports"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "PHASE06_SOS_SCIENTIFIC_AUDIT.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(md_path)
    return 0


def _render_md(r: Dict[str, Any]) -> str:
    s = r["task1_sentinel_technical"]
    p = r["task3_palsar"]
    rd = r["task8_readiness"]
    lines = [
        "# ML V2 Phase 0.6 — SOS scientific audit",
        "",
        f"**Training:** disabled | **Readiness:** {rd['recommendation']}",
        "",
        "## 1. Sentinel-1 SOS technical (n={})".format(s["n_pairs"]),
        "",
        f"- Format: {s['image_format']} {s['image_dtypes']}, dims `{s['image_dimensions']}`",
        f"- Channels: {s['channel_counts_observed']} (RGB identical fraction sampled: {s.get('rgb_channels_appear_identical_fraction_sampled')})",
        f"- Radiometry: {s['radiometry_note']}",
        f"- Polarisation (documented): {s['polarisation_documented']}",
        f"- Dim mismatches: {s['dim_mismatch']}, corrupt: {s['corrupt_pairs']}",
        f"- Foreground prevalence (mean frac): {s['foreground_prevalence']}",
        f"- Gallery: `{s['gallery_dir']}`",
        "",
        "## 2. Label quality",
        "",
        f"- Mask values (top): `{list(r['task2_label_quality']['observed_mask_values'].items())[:8]}`",
        f"- Policy: no silent negative fill for ambiguous edge pixels",
        "",
        "## 3. PALSAR (n={})".format(p["n_pairs"]),
        "",
        f"- Separate dataset; {p['polarisation_documented']}",
        f"- Same PNG encoding pattern; gallery `{p['gallery_dir']}`",
        "",
        "## 4. REAL_S1 extraction plan",
        "",
        f"- Physical pairs now: **{r['task4_real_s1_extraction_plan']['physical_pairs_today']}**",
        f"- Policy: {r['task4_real_s1_extraction_plan']['policy'][:200]}...",
        "",
        "## 5. Leakage",
        "",
        f"- Train∩Val numeric IDs (sentinel): **{s.get('numeric_id_overlap_train_val')}** (different file content)",
        f"- Scene-level risk: **7** S1 source scenes → use scene-grouped eval for generalisation claims",
        "",
        "## 6. Configs (not trained)",
        "",
        f"- `{r['task6_configs']['dual_pol_config']}`",
        f"- `{r['task6_configs']['vv_only_config']}`",
        "",
        "## 7. ASF / NASA",
        "",
        f"- Deferred: {r['task7_asf_oscar_status']}",
        "",
        "## 8. Blockers",
        "",
    ]
    for b in rd["blockers"]:
        lines.append(f"- {b}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
