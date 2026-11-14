"""
ML V3 Phase 0.16 — Cantarell domain adaptation (SOS init fine-tune).

Does not modify experiments/ml_v2/sos_vv_baseline_seed42/checkpoints/checkpoint_best.pt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.external.cantarell_tiles import (
    MASK_POLICY_CANTARELL,
    CantarellTileDataset,
    build_train_tile_index,
    compute_sampler_weights,
    verify_cantarell_dataset,
    write_training_manifest,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_split
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.inference.sos_vv import CHECKPOINT_SHA256, default_checkpoint_path
from ml.losses.masked_segmentation import masked_bce_dice
from ml.losses.masked_tversky import masked_bce_tversky
from ml.models.registry import build_model
from ml.utils.gpu_safety import (
    THERMAL_EXIT_CODE,
    GpuSafetyWatcher,
    ThermalEmergency,
    assert_training_allowed,
    is_emergency_latched,
    load_policy,
    read_gpu_temp_once,
    wait_temp_stable,
)

EXP_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_finetune_v0"
INIT_CKPT = default_checkpoint_path(ROOT)
REPORT_PATH = ROOT / "docs" / "ML_V3_PHASE016_DOMAIN_ADAPTATION_REPORT.md"
PHASE014_SUMMARY = ROOT / "experiments" / "ml_v2" / "sos_vv_baseline_seed42" / "phase014_external_validation" / "phase014_summary.json"

SEED = 42
MAX_EPOCHS = 20
PATIENCE = 5
BATCH_SIZE = 2
WORKERS = 0
LR = 1e-5
BASE_FEATURES = 32
THRESHOLD = 0.50


def _batch_ints(val: Any) -> List[int]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    if isinstance(val, torch.Tensor):
        return [int(x) for x in val.detach().cpu().reshape(-1).tolist()]
    return [int(val)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def preflight(dataset_root: Path) -> Dict[str, Any]:
    pol = load_policy()
    ds_audit = verify_cantarell_dataset(dataset_root)
    temp = read_gpu_temp_once()
    info: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "0.16",
        "dataset_audit": ds_audit,
        "mask_policy": MASK_POLICY_CANTARELL,
        "init_checkpoint": str(INIT_CKPT),
        "init_checkpoint_exists": INIT_CKPT.is_file(),
        "gpu_policy": pol.as_dict(),
        "gpu_temp_c": temp,
        "cuda_available": torch.cuda.is_available(),
        "thermal_latched": is_emergency_latched(),
        "marinex_data_root": os.environ.get("MARINEX_DATA_ROOT", ""),
    }
    if INIT_CKPT.is_file():
        sh = sha256_file(INIT_CKPT)
        info["init_checkpoint_sha256"] = sh
        info["init_checkpoint_verified"] = sh.lower() == CHECKPOINT_SHA256.lower()
    else:
        info["init_checkpoint_verified"] = False
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        free_b, total_b = torch.cuda.mem_get_info()
        info["vram_total_mib"] = round(total_b / (1024**2), 1)
        info["vram_free_mib"] = round(free_b / (1024**2), 1)
    info["cuda_ready_temp"] = temp is not None and temp <= pol.resume_c
    train_tiles = build_train_tile_index(load_split(dataset_root, "train"))
    info["train_tile_count"] = len(train_tiles)
    return info


def load_init_weights(
    model: torch.nn.Module,
    device: torch.device,
    *,
    init_ckpt: Path = INIT_CKPT,
    expected_sha: Optional[str] = CHECKPOINT_SHA256,
) -> Dict[str, Any]:
    if not init_ckpt.is_file():
        raise FileNotFoundError(init_ckpt)
    sh = sha256_file(init_ckpt)
    if expected_sha and sh.lower() != expected_sha.lower():
        raise RuntimeError(f"init checkpoint SHA mismatch: {sh}")
    state = torch.load(init_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return {
        "source_epoch": int(state.get("epoch", -1)),
        "source_format": state.get("format"),
        "sha256": sh,
        "path": str(init_ckpt),
    }


def train_one_batch(model, batch, device, opt, *, loss_mode: str = "bce_dice") -> Dict[str, float]:
    x = batch["image"].to(device)
    y = batch["mask"].to(device)
    v = batch["valid"].to(device)
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    if loss_mode == "bce_tversky":
        loss = masked_bce_tversky(logits, y, v, alpha=0.3, beta=0.7, tversky_weight=0.5)
        parts = {"train_loss": float(loss.item())}
    else:
        from ml.losses.masked_segmentation import masked_bce_with_logits, masked_dice_loss

        bce = masked_bce_with_logits(logits, y, v)
        dice = masked_dice_loss(logits, y, v)
        loss = bce + 0.5 * dice
        parts = {"train_loss": float(loss.item()), "train_bce": float(bce.item()), "train_dice_loss": float(dice.item())}
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite train loss")
    loss.backward()
    opt.step()
    return parts


def run_training(
    dataset_root: Path,
    device: torch.device,
    *,
    resume: bool,
    max_epochs: int,
    max_steps: Optional[int],
    augment: bool,
    watcher: Optional[GpuSafetyWatcher],
    exp_dir: Path = EXP_DIR,
    init_ckpt: Path = INIT_CKPT,
    init_sha: Optional[str] = CHECKPOINT_SHA256,
    loss_mode: str = "bce_dice",
    experiment_id: str = "CANTARELL_SOS_VV_FINETUNE_V0",
    sampler_fg_boost: float = 3.0,
    sampler_small_slick_extra: float = 1.0,
    sampler_weights: Optional[np.ndarray] = None,
    sampler_profile: str = "v0_fg_boost",
    sampler_category_by_tile: Optional[List[str]] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    lr: float = LR,
    patience: int = PATIENCE,
    min_epochs_before_stop: int = 0,
    tag_metrics_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    set_seed(SEED)
    exp_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = exp_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    write_training_manifest(exp_dir, dataset_root)

    train_samples = load_split(dataset_root, "train")
    val_samples = load_split(dataset_root, "val")
    tile_index = build_train_tile_index(train_samples)
    if sampler_weights is not None:
        weights = sampler_weights.astype(np.float64)
        weights /= weights.sum()
    else:
        weights = compute_sampler_weights(
            tile_index,
            {s.sample_id: s for s in train_samples},
            fg_boost=sampler_fg_boost,
            small_slick_extra=sampler_small_slick_extra,
        )
    sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(weights), replacement=True)

    cfg = {
        "experiment_id": experiment_id,
        "loss_mode": loss_mode,
        "sampler_fg_boost": sampler_fg_boost,
        "sampler_small_slick_extra": sampler_small_slick_extra,
        "sampler_profile": sampler_profile,
        "seed": SEED,
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "min_epochs_before_stop": min_epochs_before_stop,
        "batch_size": BATCH_SIZE,
        "workers": WORKERS,
        "amp": False,
        "lr": lr,
        "model": {"name": "unet", "in_channels": 1, "base_features": BASE_FEATURES},
        "init_checkpoint": str(init_ckpt.relative_to(ROOT)),
        "init_sha256": init_sha,
        "loss": "masked_bce + 0.5 * masked_dice" if loss_mode == "bce_dice" else "masked_bce + 0.5 * tversky(beta=0.7)",
        "mask_policy": MASK_POLICY_CANTARELL,
        "evaluation_scope": "CANTARELL_SCENE_TILED_VAL",
        "checkpoint_selection": "val_micro_dice_at_0.50",
    }
    if extra_config:
        cfg.update(extra_config)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    model = build_model("unet", in_channels=1, num_classes=1, base_features=BASE_FEATURES).to(device)
    init_meta = load_init_weights(model, device, init_ckpt=init_ckpt, expected_sha=init_sha)
    (exp_dir / "init_provenance.json").write_text(json.dumps(init_meta, indent=2), encoding="utf-8")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    train_ds = CantarellTileDataset(train_samples, tile_index, augment=augment, seed=SEED)
    train_dl = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=WORKERS,
    )

    start_epoch = 0
    best_dice = -1.0
    best_epoch = -1
    patience_left = patience
    history: List[Dict[str, Any]] = []
    ckpt_last = checkpoints / "checkpoint_last.pt"
    ckpt_best = checkpoints / "checkpoint_best.pt"

    def payload(epoch_idx: int, step: int, val_out: Optional[dict]) -> dict:
        return {
            "format": "cantarell_sos_finetune_v0",
            "epoch": epoch_idx,
            "step_in_epoch": step,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "best_val_micro_dice": best_dice,
            "best_epoch": best_epoch,
            "patience_left": patience_left,
            "config": cfg,
            "init_provenance": init_meta,
            "val_metrics": val_out,
        }

    if resume and ckpt_last.is_file():
        state = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        best_dice = float(state.get("best_val_micro_dice", best_dice))
        best_epoch = int(state.get("best_epoch", best_epoch))
        patience_left = int(state.get("patience_left", patience))
        hist_path = exp_dir / "epoch_history.json"
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))

    stop_reason = "max_epochs"
    t0 = time.time()
    global_step = 0
    draw_by_image: Dict[str, int] = defaultdict(int)
    draw_by_tile: Dict[int, int] = defaultdict(int)
    epoch_prop_path = exp_dir / "sampler_epoch_proportions.jsonl"
    try:
        for epoch in range(start_epoch, max_epochs):
            model.train()
            train_losses: List[float] = []
            train_bces: List[float] = []
            train_dice_losses: List[float] = []
            step = 0
            epoch_cat: Dict[str, int] = defaultdict(int)
            epoch_image: Dict[str, int] = defaultdict(int)
            epoch_tile: Dict[int, int] = defaultdict(int)
            for batch in train_dl:
                if watcher:
                    watcher.check()
                sids = batch["sample_id"]
                if isinstance(sids, (list, tuple)):
                    for sid in sids:
                        sid_s = str(sid)
                        draw_by_image[sid_s] += 1
                        epoch_image[sid_s] += 1
                else:
                    sid_s = str(sids)
                    draw_by_image[sid_s] += 1
                    epoch_image[sid_s] += 1
                for ti in _batch_ints(batch.get("dataset_tile_idx")):
                    draw_by_tile[ti] += 1
                    epoch_tile[ti] += 1
                    if sampler_category_by_tile and 0 <= ti < len(sampler_category_by_tile):
                        epoch_cat[sampler_category_by_tile[ti]] += 1
                vf = float(batch["valid_fraction"].min() if hasattr(batch["valid_fraction"], "min") else batch["valid_fraction"])
                if vf <= 0.01:
                    continue
                lp = train_one_batch(model, batch, device, opt, loss_mode=loss_mode)
                train_losses.append(lp["train_loss"])
                if "train_bce" in lp:
                    train_bces.append(lp["train_bce"])
                    train_dice_losses.append(lp["train_dice_loss"])
                step += 1
                global_step += 1
                if max_steps is not None and global_step >= max_steps:
                    stop_reason = f"max_steps_{max_steps}"
                    break
            n_ep_draws = sum(epoch_cat.values()) or max(sum(epoch_tile.values()), 1)
            prop_row = {
                "epoch": epoch,
                "n_draws": int(n_ep_draws),
                "category_fractions": {k: v / n_ep_draws for k, v in epoch_cat.items()},
                "max_image_draws": int(max(epoch_image.values())) if epoch_image else 0,
                "max_tile_draws": int(max(epoch_tile.values())) if epoch_tile else 0,
                "unique_tiles": len(epoch_tile),
            }
            with epoch_prop_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(prop_row) + "\n")
            val_out = evaluate_scenes(model, val_samples, device, threshold=THRESHOLD, watcher=watcher)
            val_dice = float(val_out["micro"]["dice"])
            tag_extra: Dict[str, Any] = {}
            if tag_metrics_fn is not None:
                tag_extra = tag_metrics_fn(model, val_samples, device)
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
                "train_bce": float(np.mean(train_bces)) if train_bces else float("nan"),
                "train_dice_loss": float(np.mean(train_dice_losses)) if train_dice_losses else float("nan"),
                "val_micro_dice": val_dice,
                "val_micro_iou": val_out["micro"]["iou"],
                "val_precision": val_out["micro"]["precision"],
                "val_recall": val_out["micro"]["recall"],
                "val_macro_dice": val_out["macro_dice"],
                "val_fpr": val_out["micro"]["false_positive_rate"],
                "val_fnr": val_out["micro"]["false_negative_rate"],
                "val_pr_auc": val_out["micro"].get("pr_auc"),
                "mean_pred_fg": val_out["mean_pred_fg_fraction"],
                "mean_gt_fg": val_out["mean_gt_fg_fraction"],
                "lr": float(opt.param_groups[0]["lr"]),
                "val_fp_pixels": int(val_out["micro"]["fp_pixels"]),
                "val_fn_pixels": int(val_out["micro"]["fn_pixels"]),
                **tag_extra,
            }
            if watcher:
                row["gpu_temp_max_c"] = watcher.max_temp
                row["thermal_pauses"] = watcher.pauses
            history.append(row)
            (exp_dir / "epoch_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            with (exp_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(history)

            atomic_torch_save(payload(epoch, step, val_out), ckpt_last)
            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch
                patience_left = patience
                atomic_torch_save(payload(epoch, step, val_out), ckpt_best)
            else:
                if epoch >= min_epochs_before_stop:
                    patience_left -= 1
                    if patience_left <= 0:
                        stop_reason = f"early_stopping (patience {patience})"
                        break

            print(
                f"epoch {epoch + 1}/{max_epochs}: train_loss={row['train_loss']:.4f} "
                f"val_dice={val_dice:.4f} prec={row['val_precision']:.4f} rec={row['val_recall']:.4f}"
            )
            if max_steps is not None and global_step >= max_steps:
                break
    except ThermalEmergency as e:
        stop_reason = f"thermal_emergency: {e}"
        ep = history[-1]["epoch"] if history else 0
        atomic_torch_save(payload(ep, 0, None), ckpt_last)
    finally:
        if watcher:
            watcher.close()

    result = {
        "status": "completed" if "thermal" not in stop_reason else "thermal_stopped",
        "stop_reason": stop_reason,
        "best_epoch": best_epoch,
        "best_val_micro_dice": best_dice,
        "epochs_ran": len(history),
        "duration_s": round(time.time() - t0, 1),
        "checkpoint_best_sha256": sha256_file(ckpt_best) if ckpt_best.is_file() else None,
        "checkpoint_last_sha256": sha256_file(ckpt_last) if ckpt_last.is_file() else None,
        "history": history,
    }
    if watcher:
        result["watcher_stats"] = watcher.stats()
    if draw_by_image:
        top_images = sorted(draw_by_image.items(), key=lambda x: -x[1])[:25]
        sampler_log = {
            "sampler_profile": sampler_profile,
            "total_tile_draws": int(sum(draw_by_image.values())),
            "unique_images": len(draw_by_image),
            "top_images_by_draws": top_images,
            "top_tiles_by_draws": sorted(draw_by_tile.items(), key=lambda x: -x[1])[:25],
        }
        (exp_dir / "sampler_draw_counts.json").write_text(json.dumps(sampler_log, indent=2), encoding="utf-8")
        result["sampler_draw_counts_path"] = "sampler_draw_counts.json"
    (exp_dir / "training_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_final_test(dataset_root: Path, device: torch.device) -> Dict[str, Any]:
    ckpt = EXP_DIR / "checkpoints" / "checkpoint_best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError("checkpoint_best.pt missing — train and select checkpoint first")
    freeze_path = EXP_DIR / "test_freeze.json"
    if freeze_path.is_file():
        prev = json.loads(freeze_path.read_text(encoding="utf-8"))
        if prev.get("executed"):
            raise RuntimeError("Final test already executed; refusing re-run (test set is locked)")

    model = build_model("unet", in_channels=1, num_classes=1, base_features=BASE_FEATURES).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test_samples = load_split(dataset_root, "test")
    out = evaluate_scenes(model, test_samples, device, threshold=THRESHOLD)
    zero_shot = {}
    if PHASE014_SUMMARY.is_file():
        zero_shot = json.loads(PHASE014_SUMMARY.read_text(encoding="utf-8")).get("primary_test_n22", {}).get("micro_at_0_50", {})

    body = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "executed": True,
        "threshold": THRESHOLD,
        "checkpoint_sha256": sha256_file(ckpt),
        "best_epoch": state.get("epoch"),
        "test_metrics": out,
        "zero_shot_phase_0_14_reference": zero_shot,
    }
    freeze_path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    (EXP_DIR / "phase016_test_results.json").write_text(json.dumps(body, indent=2), encoding="utf-8")

    gal = EXP_DIR / "test_gallery"
    gal.mkdir(parents=True, exist_ok=True)
    from ml.evaluation.external.cantarell2020 import load_sar_uint8_vv, load_mask_binary
    from ml.evaluation.external.scene_infer import infer_scene_prob

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        model.eval()
        for s in test_samples:
            img, _ = load_sar_uint8_vv(s.image_path)
            gt = load_mask_binary(s.mask_path)
            prob = infer_scene_prob(model, img, device)
            pred = (prob >= THRESHOLD).astype(np.uint8)
            overlay = np.stack([img / 255.0] * 3, axis=-1)
            overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.4, 0, 1)
            overlay[..., 2] = np.clip(overlay[..., 2] + gt * 0.4, 0, 1)
            fig, ax = plt.subplots(1, 5, figsize=(14, 2.8))
            for i, (arr, title) in enumerate(
                [(img, "SAR"), (gt, "GT"), (prob, "Prob"), (pred, "Bin"), (overlay, "Overlay")]
            ):
                ax[i].imshow(arr, cmap="gray" if title != "Prob" else "magma", vmin=0, vmax=1 if title == "Prob" else None)
                ax[i].set_title(title)
                ax[i].axis("off")
            fig.savefig(gal / f"{s.sample_id}.png", dpi=100)
            plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        body["gallery_error"] = str(exc)

    return body


def write_report(preflight: Dict[str, Any], train: Optional[Dict], test: Optional[Dict]) -> None:
    lines = [
        "# ML V3 Phase 0.16 — Cantarell domain adaptation",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Initial checkpoint",
        f"- Path: `{INIT_CKPT.relative_to(ROOT)}`",
        f"- Verified SHA256: **{preflight.get('init_checkpoint_verified')}**",
        "",
        "## Dataset",
        f"- Audit OK: **{preflight.get('dataset_audit', {}).get('ok')}**",
        f"- Train tiles: **{preflight.get('train_tile_count')}**",
        f"- Mask policy: **{MASK_POLICY_CANTARELL}** (not SOS >=200)",
        "",
    ]
    if train:
        lines.extend(
            [
                "## Training",
                f"- Status: **{train.get('status')}** ({train.get('stop_reason')})",
                f"- Best epoch: **{train.get('best_epoch')}**",
                f"- Best val micro Dice: **{train.get('best_val_micro_dice'):.4f}**",
                f"- Best checkpoint SHA256: `{train.get('checkpoint_best_sha256')}`",
                "",
            ]
        )
    else:
        lines.append("## Training\n\n_NOT EXECUTED_\n")
    if test:
        mic = test["test_metrics"]["micro"]
        z = test.get("zero_shot_phase_0_14_reference", {})
        lines.extend(
            [
                "## Final test (22 images, frozen @ 0.50)",
                f"- Dice: **{mic.get('dice'):.4f}** (zero-shot ref **{z.get('dice')}**)",
                f"- IoU: **{mic.get('iou'):.4f}** (zero-shot ref **{z.get('iou')}**)",
                f"- Precision: **{mic.get('precision'):.4f}**",
                f"- Recall: **{mic.get('recall'):.4f}**",
                "",
            ]
        )
    else:
        lines.append("## Final test\n\n_PENDING — run `--final-test` after training freeze_\n")
    lines.extend(
        [
            "## Hardware / thermal",
            f"- GPU temp at preflight: **{preflight.get('gpu_temp_c')}°C**",
            f"- Policy emergency: **{preflight['gpu_policy']['emergency_stop_c']}°C** (unchanged)",
            "",
            "## Recommendation",
            "- Compare A (Phase 0.14 zero-shot) vs B (this checkpoint) only after test block is populated.",
            "- Do not claim success from train loss alone.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true", help="2 train steps + val scenes on CPU")
    ap.add_argument("--train", action="store_true", help="Full fine-tune (GPU + thermal policy)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-launch-wait", action="store_true", help="Cloud/cool GPU — skips 600s stable wait")
    ap.add_argument("--fresh", action="store_true", help="Remove prior checkpoints before training")
    ap.add_argument("--final-test", action="store_true", help="One-shot locked test evaluation")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = args.dataset_root or default_dataset_root()
    pf = preflight(root)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
    print(json.dumps({"preflight_ok": pf["dataset_audit"]["ok"], "init_verified": pf.get("init_checkpoint_verified")}, indent=2))

    if not pf["dataset_audit"]["ok"] or not pf.get("init_checkpoint_verified"):
        write_report(pf, None, None)
        return 1

    if args.preflight_only:
        write_report(pf, None, None)
        return 0

    if args.final_test:
        dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        test_out = run_final_test(root, dev)
        train = json.loads((EXP_DIR / "training_result.json").read_text(encoding="utf-8")) if (EXP_DIR / "training_result.json").is_file() else None
        write_report(pf, train, test_out)
        print(json.dumps({"test_dice": test_out["test_metrics"]["micro"]["dice"]}, indent=2))
        return 0

    if args.cpu_smoke:
        dev = torch.device("cpu")
        train = run_training(root, dev, resume=False, max_epochs=1, max_steps=2, augment=False, watcher=None)
        write_report(pf, train, None)
        return 0

    if not args.train:
        write_report(pf, None, None)
        print("No action: use --cpu-smoke, --train, or --final-test")
        return 0

    if args.fresh:
        for p in (EXP_DIR / "checkpoints").glob("*.pt"):
            p.unlink()
        for name in ("epoch_history.json", "history.csv", "training_result.json"):
            path = EXP_DIR / name
            if path.is_file():
                path.unlink()

    try:
        assert_training_allowed()
    except SystemExit:
        return THERMAL_EXIT_CODE

    if not torch.cuda.is_available():
        print("CUDA required for --train; use cloud GPU or --cpu-smoke")
        return 2

    pol = load_policy()
    events_path = EXP_DIR / "thermal_events.jsonl"
    if not args.resume and not args.skip_launch_wait:
        try:
            stable = wait_temp_stable(pol, events_path=events_path)
            pf["launch_stable_completed_c"] = stable
            (EXP_DIR / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
        except ThermalEmergency as exc:
            write_report(pf, None, None)
            print("LAUNCH ABORT:", exc)
            return THERMAL_EXIT_CODE

    device = torch.device("cuda")
    watcher = GpuSafetyWatcher(pol, events_path=events_path)
    train = run_training(
        root,
        device,
        resume=args.resume,
        max_epochs=MAX_EPOCHS,
        max_steps=None,
        augment=True,
        watcher=watcher,
    )
    write_report(pf, train, None)
    if train.get("status") == "thermal_stopped":
        return THERMAL_EXIT_CODE
    return 0 if train.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
