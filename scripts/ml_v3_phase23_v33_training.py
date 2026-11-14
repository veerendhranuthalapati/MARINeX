"""
ML V3 Phase 0.23 — V3.3 controlled fine-tuning, validation, selection.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.external.cantarell_slick_components import audit_train_split
from ml.data.external.cantarell_tiles import (
    CantarellTileDataset,
    build_train_tile_index,
    compute_sampler_weights_v33,
    preprocess_cantarell_mask_array,
    verify_cantarell_dataset,
)
from ml.evaluation.external.cantarell2020 import (
    default_dataset_root,
    load_mask_binary,
    load_sar_uint8_vv,
    load_split,
)
from ml.evaluation.external.cantarell_recall_analysis import (
    classify_slick_morphology,
    render_paired_v3_v31_panel,
)
from ml.evaluation.external.cantarell_scene_metrics import evaluate_scenes
from ml.evaluation.external.scene_infer import infer_scene_prob
from ml.evaluation.metrics import confusion_counts, pixel_metrics_from_counts
from ml.inference.cantarell_v3 import CHECKPOINT_SHA256 as V3_SHA, default_checkpoint_path, load_cantarell_v3_model, sha256_file
from ml.models.registry import build_model

V3_CKPT = default_checkpoint_path(ROOT)
EXP_DIR = ROOT / "experiments" / "ml_v3" / "cantarell_sos_small_slick_v33"
PHASE_DIR = ROOT / "experiments" / "ml_v3" / "phase023_v33_training"
REPORT = ROOT / "docs" / "ML_V3_PHASE023_V33_TRAINING_REPORT.md"
BASELINE_JSON = ROOT / "experiments" / "ml_v3" / "phase022_readiness" / "acceptance_criteria.json"
PRIMARY = 0.50
LR = 3e-6
PATIENCE = 12
MIN_EPOCHS = 8
MAX_EPOCHS = 20


def _phase16():
    path = ROOT / "scripts" / "ml_v3_phase16_cantarell_finetune.py"
    spec = importlib.util.spec_from_file_location("p16", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def load_baseline() -> Dict[str, Any]:
    return json.loads(BASELINE_JSON.read_text(encoding="utf-8"))["champion_exact"]


@torch.no_grad()
def tag_recall_metrics(model: torch.nn.Module, val_samples, device: torch.device) -> Dict[str, Any]:
    small, thin = [], []
    for s in val_samples:
        img, _ = load_sar_uint8_vv(s.image_path)
        gt = load_mask_binary(s.mask_path)
        prob = infer_scene_prob(model, img, device)
        morph = classify_slick_morphology(gt, img, prob, threshold=PRIMARY)
        rec = morph.get("pixel_recall", 0.0)
        tags = morph.get("tags", [])
        if "small_slick" in tags:
            small.append(rec)
        if "thin_elongated" in tags:
            thin.append(rec)
    return {
        "small_slick_mean_recall": float(np.mean(small)) if small else None,
        "thin_elongated_mean_recall": float(np.mean(thin)) if thin else None,
        "n_small_slick_val": len(small),
        "n_thin_elongated_val": len(thin),
    }


def hardware_gate() -> Dict[str, Any]:
    gate: Dict[str, Any] = {"cuda": torch.cuda.is_available(), "policy_path": str(ROOT / "configs/gpu_safety.yaml")}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gate["gpu_name"] = props.name
        gate["vram_mib"] = round(props.total_memory / (1024**2), 1)
        gate["is_rtx_3060_laptop"] = "3060" in props.name and "Laptop" in props.name
    from ml.utils.gpu_safety import load_policy, read_gpu_temp_once

    pol = load_policy()
    gate["gpu_policy"] = pol.as_dict()
    gate["temp_c_idle"] = read_gpu_temp_once()
    gate["unattended_laptop_allowed"] = False
    gate["proceed_training"] = bool(gate["cuda"]) and gate.get("temp_c_idle", 99) <= pol.resume_c + 10
    return gate


def preflight(root: Path) -> Dict[str, Any]:
    p16 = _phase16()
    baseline = load_baseline()
    sh = sha256_file(V3_CKPT)
    ok_ckpt = sh.lower() == V3_SHA.lower()
    ds = verify_cantarell_dataset(root)
    thresholds = audit_train_split(root)["thresholds_train_only"]
    train = load_split(root, "train")
    records = build_train_tile_index(train)
    sid = {s.sample_id: s for s in train}
    w, meta = compute_sampler_weights_v33(records, sid, thresholds)
    categories = [m["sampling_category"] for m in meta]
    hw = hardware_gate()
    out: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "v3_checkpoint_sha": sh,
        "v3_checkpoint_ok": ok_ckpt,
        "baseline": baseline,
        "dataset_audit": ds,
        "splits": {k: len(load_split(root, k)) for k in ("train", "val", "test")},
        "sampler_mass": {c: float(w[[i for i, m in enumerate(meta) if m["sampling_category"] == c]].sum()) for c in ("natural", "small", "thin", "hard_negative")},
        "hardware": hw,
        "mask_policy_note": "Frozen V3 Cantarell pipeline positive_if_gt0_v1 (not SOS>=200); 255=ignore in corpus",
    }
    if not ok_ckpt or ds.get("errors"):
        out["preflight_pass"] = False
        return out
    if not torch.cuda.is_available():
        out["preflight_pass"] = False
        out["blocker"] = "CUDA unavailable"
        return out
    device = torch.device("cuda")
    model = build_model("unet", in_channels=1, num_classes=1, base_features=32).to(device)
    p16.load_init_weights(model, device, init_ckpt=V3_CKPT, expected_sha=V3_SHA)
    ds_set = CantarellTileDataset(train, records, augment=False, seed=42)
    loader = torch.utils.data.DataLoader(ds_set, batch_size=2, sampler=torch.utils.data.SubsetRandomSampler([0, 1]))
    batch = next(iter(loader))
    lp = p16.train_one_batch(model, batch, device, opt=torch.optim.AdamW(model.parameters(), lr=LR), loss_mode="bce_dice")
    val_sample = load_split(root, "val")[:1]
    ev = evaluate_scenes(model, val_sample, device, threshold=PRIMARY)
    out["single_batch_loss"] = lp
    out["single_scene_val"] = ev["micro"]
    raw = np.array([0, 1, 2, 255], dtype=np.uint8).reshape(2, 2)
    tgt, valid = preprocess_cantarell_mask_array(raw)
    out["ambiguous_mask_test"] = {"target_sum": float(tgt.sum()), "valid_sum": float(valid.sum())}
    out["preflight_pass"] = True
    return out


def evaluate_gates(v33_micro: Dict[str, float], tag: Dict[str, Any], baseline: Dict[str, Any], baseline_tags: Dict[str, Any]) -> Dict[str, Any]:
    gates = {
        "dice": v33_micro["dice"] > baseline["dice"],
        "precision": v33_micro["precision"] >= baseline["precision"],
        "recall": v33_micro["recall"] > baseline["recall"],
        "fp_pixels": int(v33_micro["fp_pixels"]) <= int(baseline["fp_pixels"]),
        "small_slick_recall": False,
        "thin_slick_recall": False,
    }
    bsmall = baseline_tags.get("small_slick_mean_recall")
    bthin = baseline_tags.get("thin_elongated_mean_recall")
    if tag.get("small_slick_mean_recall") is not None and bsmall is not None:
        gates["small_slick_recall"] = tag["small_slick_mean_recall"] > bsmall
    if tag.get("n_thin_elongated_val", 0) >= 5 and tag.get("thin_elongated_mean_recall") is not None and bthin is not None:
        gates["thin_slick_recall"] = tag["thin_elongated_mean_recall"] > bthin
    elif tag.get("n_thin_elongated_val", 0) < 5:
        gates["thin_slick_recall"] = None
    required = ("dice", "precision", "recall", "fp_pixels", "small_slick_recall")
    gates["all_pass"] = all(bool(gates[k]) for k in required)
    if gates.get("thin_slick_recall") is None:
        gates["thin_slick_recall_status"] = "cannot_establish_n_lt_5"
        gates["all_pass"] = False
    elif not gates["thin_slick_recall"]:
        gates["all_pass"] = False
    return gates


@torch.no_grad()
def eval_v3_tags(device: torch.device, root: Path) -> Dict[str, Any]:
    model, _ = load_cantarell_v3_model(V3_CKPT, device=device)
    return tag_recall_metrics(model, load_split(root, "val"), device)


def plot_history(history: List[Dict[str, Any]], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]

    def _save(y, ylab, fname):
        plt.figure()
        plt.plot(ep, y)
        plt.xlabel("epoch")
        plt.ylabel(ylab)
        plt.savefig(out / fname)
        plt.close()

    _save([h.get("val_micro_dice") for h in history], "val micro dice", "val_dice.png")
    _save([h.get("val_precision") for h in history], "precision", "val_precision.png")
    _save([h.get("val_recall") for h in history], "recall", "val_recall.png")
    _save([h.get("val_fp_pixels") for h in history], "FP pixels", "val_fp_pixels.png")
    _save([h.get("small_slick_mean_recall") for h in history], "small slick recall", "small_slick_recall.png")
    _save([h.get("train_loss") for h in history], "train loss", "train_loss.png")


def write_report(data: Dict[str, Any]) -> None:
    b = data["baseline"]
    g = data["gates"]
    tr = data.get("training", {})
    best = data.get("best_val", {})
    lines = [
        "# ML V3 Phase 0.23 — V3.3 training report",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## A. Executive summary",
        "",
        f"- Training started: **{data.get('training_started')}**",
        f"- Training completed: **{data.get('training_completed')}**",
        f"- Hardware: {data.get('hardware_note')}",
        f"- All six gates: **{g.get('all_pass')}**",
        f"- Decision: **{data.get('final_status')}**",
        "",
        "## B. Setup",
        "",
        f"- Init: V3 `{V3_SHA}`",
        f"- LR: {LR}, patience: {PATIENCE}, min_epochs: {MIN_EPOCHS}",
        f"- Sampler: v33 92/5/2/1, no fg_boost",
        f"- Mask policy: frozen Cantarell `positive_if_gt0_v1`",
        "",
        "## C. Epoch table",
        "",
        f"See `{PHASE_DIR / 'epoch_table.csv'}`",
        "",
        "## D. V3 vs V3.3 best",
        "",
        "| Metric | V3 | V3.3 |",
        "|--------|-----|------|",
        f"| Dice | {b['dice']:.10f} | {best.get('dice', 'n/a')} |",
        f"| Precision | {b['precision']:.10f} | {best.get('precision', 'n/a')} |",
        f"| Recall | {b['recall']:.10f} | {best.get('recall', 'n/a')} |",
        f"| FP px | {b['fp_pixels']} | {best.get('fp_pixels', 'n/a')} |",
        "",
        "## J. Acceptance gates",
        "",
        "| Gate | Pass |",
        "|------|------|",
    ]
    for k, v in g.items():
        if k == "all_pass":
            continue
        lines.append(f"| {k} | {v} |")
    lines.extend(
        [
            "",
            "## L. Recommendation",
            "",
            data.get("recommendation", ""),
            "",
            f"Test evaluation: **{data.get('test_evaluated', 'NO')}**",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--skip-launch-wait", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = args.dataset_root or default_dataset_root()
    PHASE_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline()

    pf = preflight(root)
    (PHASE_DIR / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
    if not pf.get("preflight_pass"):
        print(json.dumps({"preflight_pass": False, "pf": pf}, indent=2))
        return 2

    if args.preflight_only and not args.train:
        print(json.dumps({"preflight_pass": True}, indent=2))
        return 0

    if not args.train:
        print("Use --train to launch after preflight")
        return 0

    hw = pf["hardware"]
    if hw.get("is_rtx_3060_laptop"):
        print("NOTE: RTX 3060 Laptop — unattended training discouraged; thermal watcher active.")

    p16 = _phase16()
    from ml.utils.gpu_safety import (
        GpuSafetyWatcher,
        THERMAL_EXIT_CODE,
        ThermalEmergency,
        assert_training_allowed,
        load_policy,
        wait_temp_stable,
    )

    try:
        assert_training_allowed()
    except SystemExit:
        return THERMAL_EXIT_CODE
    device = torch.device("cuda")
    pol = load_policy()
    events = EXP_DIR / "thermal_events.jsonl"
    if not args.resume and not args.skip_launch_wait:
        try:
            wait_temp_stable(pol, events_path=events)
        except ThermalEmergency as e:
            (PHASE_DIR / "blocker.json").write_text(json.dumps({"reason": str(e)}), encoding="utf-8")
            return THERMAL_EXIT_CODE

    thresholds = audit_train_split(root)["thresholds_train_only"]
    train = load_split(root, "train")
    records = build_train_tile_index(train)
    sid = {s.sample_id: s for s in train}
    w_v33, meta = compute_sampler_weights_v33(records, sid, thresholds)
    categories = [m["sampling_category"] for m in meta]
    (PHASE_DIR / "sampler_design.json").write_text(
        json.dumps({"mass": pf["sampler_mass"], "n_tiles": len(meta)}, indent=2),
        encoding="utf-8",
    )

    baseline_tags = eval_v3_tags(device, root)
    (PHASE_DIR / "v3_baseline_tags.json").write_text(json.dumps(baseline_tags, indent=2), encoding="utf-8")

    t0 = time.time()
    watcher = GpuSafetyWatcher(pol, events_path=events)
    training_started = True
    training = p16.run_training(
        root,
        device,
        resume=args.resume,
        max_epochs=MAX_EPOCHS,
        max_steps=None,
        augment=True,
        watcher=watcher,
        exp_dir=EXP_DIR,
        init_ckpt=V3_CKPT,
        init_sha=V3_SHA,
        loss_mode="bce_dice",
        experiment_id="CANTARELL_SOS_SMALL_SLICK_V33",
        sampler_weights=w_v33,
        sampler_profile="v33_mild_stratified",
        sampler_category_by_tile=categories,
        lr=LR,
        patience=PATIENCE,
        min_epochs_before_stop=MIN_EPOCHS,
        tag_metrics_fn=tag_recall_metrics,
        extra_config={
            "phase": "0.23",
            "sampler_target_mix": {"natural": 0.92, "small": 0.05, "thin": 0.02, "hard_negative": 0.01},
            "no_fg_boost": True,
            "min_epochs_before_stop": MIN_EPOCHS,
        },
    )
    training_completed = training.get("status") == "completed"
    history = training.get("history", [])
    if history:
        with (PHASE_DIR / "epoch_table.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        plot_history(history, PHASE_DIR / "plots")

    ckpt = EXP_DIR / "checkpoints" / "checkpoint_best.pt"
    best_val: Dict[str, Any] = {}
    gates: Dict[str, Any] = {"all_pass": False}
    test_evaluated = "NO"
    if ckpt.is_file():
        model, _ = load_cantarell_v3_model(ckpt, device=device, verify_sha=False)
        val = load_split(root, "val")
        ev = evaluate_scenes(model, val, device, threshold=PRIMARY)
        tags = tag_recall_metrics(model, val, device)
        best_val = {**ev["micro"], **tags}
        gates = evaluate_gates(ev["micro"], tags, baseline, baseline_tags)
        (PHASE_DIR / "validation_best.json").write_text(json.dumps({"micro": ev["micro"], "tags": tags, "gates": gates}, indent=2), encoding="utf-8")

        gal = PHASE_DIR / "gallery"
        v3m, _ = load_cantarell_v3_model(V3_CKPT, device=device)
        for s in val[:10]:
            img, _ = load_sar_uint8_vv(s.image_path)
            gt = load_mask_binary(s.mask_path)
            p3 = infer_scene_prob(v3m, img, device)
            p33 = infer_scene_prob(model, img, device)
            render_paired_v3_v31_panel(gal / f"{s.sample_id}.png", img, gt, p3, p33, PRIMARY, title=s.sample_id)

        if gates.get("all_pass"):
            test_evaluated = "YES — deferred to manual freeze step (v3 test_freeze untouched)"
        else:
            test_evaluated = "NO — gates failed"

    if gates.get("all_pass"):
        final_status = "EXPERIMENTAL_CANDIDATE"
        recommendation = "All gates passed — freeze checkpoint and schedule one-shot locked test (separate runner; do not reuse V3 test_freeze)."
    elif training_completed:
        final_status = "REJECTED"
        recommendation = "Retain V3 champion."
    else:
        final_status = "INCOMPLETE"
        recommendation = "Safe rerun on cloud GPU recommended."

    summary = {
        "training_started": training_started,
        "training_completed": training_completed,
        "baseline": baseline,
        "baseline_tags": baseline_tags,
        "training": training,
        "best_val": best_val,
        "gates": gates,
        "hardware_note": hw,
        "final_status": final_status,
        "recommendation": recommendation,
        "test_evaluated": test_evaluated,
        "duration_s": round(time.time() - t0, 1),
        "report": str(REPORT),
        "best_ckpt": str(ckpt),
    }
    (PHASE_DIR / "phase023_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_report(summary)

    print(
        json.dumps(
            {
                "training_started": "YES",
                "training_completed": "YES" if training_completed else "NO",
                "source_checkpoint_verified": "YES",
                "best_epoch": training.get("best_epoch"),
                "best_val_dice": best_val.get("dice"),
                "gates_pass": gates.get("all_pass"),
                "final_status": final_status,
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
