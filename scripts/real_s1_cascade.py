"""REAL_S1 staged cascade runner. TRAIN/VAL only. Never opens TEST or Part III."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.cascade.classifier import build_classifier, fit_oil_threshold, prepare_classifier_input
from ml.cascade.data import SCENE_LABELS, iter_split, load_scene
from ml.cascade.gates import GATES, apply_gate
from ml.cascade.infer import (
    load_a1b,
    load_s1,
    load_s1_refs,
    prepare_segmenter_image,
    reconstruct_map,
    score_map,
)
from ml.cascade.scene_score import SCENE_SCORES
from ml.evaluation.metrics import pixel_metrics_from_counts, scene_score_auc
from ml.evaluation.real_s1_val import append_partial, read_partial, scene_record, summarize, table_from_records
from ml.utils.gpu_safety import GpuSafetyWatcher, ThermalEmergency, load_policy

OUT = ROOT / "reports" / "cascade_2026-12-26"
RUN = ROOT / "experiments" / "runs_new" / "cascade_2026-12-26"


def _log(path: Path, msg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _device(requested: str | None = None) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _watch(log_path: Path, device: str):
    if device != "cuda":
        return None
    return GpuSafetyWatcher(load_policy(), log=lambda s: _log(log_path, s))


def _threshold_index(thresholds, value: float) -> int:
    th = np.asarray(thresholds, dtype=np.float64)
    j = int(np.argmin(np.abs(th - value)))
    if abs(float(th[j]) - value) > 1e-9:
        raise RuntimeError(f"threshold {value} missing from grid")
    return j


def _score_auc(rows: list[dict], key: str) -> dict:
    labels = np.array([r["klass"] for r in rows])
    scores = np.array([r["scores"][key] for r in rows], dtype=np.float64)
    oil = labels == "oil"
    look = labels == "lookalike"
    neg = labels != "oil"
    return {
        "oil_vs_lookalike": float(scene_score_auc(oil[oil | look], scores[oil | look])),
        "oil_vs_all_negative": float(scene_score_auc(oil, scores)),
        "n_oil": int(oil.sum()),
        "n_lookalike": int(look.sum()),
        "n_negative": int(neg.sum()),
    }


def cmd_segmenter_pass(kind: str, device: str) -> None:
    out = OUT / kind
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run.log"
    partial_path = out / "partial.jsonl"
    watch = _watch(log_path, device)
    model = load_s1(device) if kind == "s1" else load_a1b(device)
    refs = load_s1_refs() if kind == "s1" else None
    done = read_partial(partial_path)
    t0 = time.time()
    try:
        for i, row in enumerate(iter_split("VAL"), start=1):
            if row["sample_id"] in done:
                continue
            if watch:
                watch.check()
            img, mask = load_scene(row["path"])
            prepared = prepare_segmenter_image(img, kind, refs)
            prob = reconstruct_map(model, prepared, device, batch_size=4 if device == "cuda" else 8)
            rec = scene_record(row["sample_id"], row["klass"], prob, mask)
            rec["scores"] = score_map(prob)
            append_partial(partial_path, rec)
            done[row["sample_id"]] = rec
            if device == "cuda":
                time.sleep(0.25)
            _log(log_path, f"{kind} VAL {len(done)}/386 {row['sample_id']} {time.time() - t0:.0f}s")
    except ThermalEmergency as exc:
        _log(log_path, f"thermal stop after {len(done)} scenes: {exc}")
        raise
    finally:
        if watch:
            watch.close()
    records = [done[row["sample_id"]] for row in iter_split("VAL")]
    score_rows = [{"sample_id": r["sample_id"], "klass": r["klass"], "scores": r["scores"]} for r in records]
    table = table_from_records(records)
    summary = summarize(table, n_boot=200, seed=42)
    counts = table["counts"]
    th = table["thresholds"]
    report = {
        "segmenter": kind,
        "n_scenes": 386,
        "test_evaluated": False,
        "seconds": time.time() - t0,
        "at_0.50": {},
        "at_0.84": {},
        "scene_scores": {name: _score_auc(score_rows, name) for name in SCENE_SCORES},
        "official_summary_report_threshold": summary.get("report_threshold"),
        "ap_grid_global": summary.get("ap_grid_global"),
    }
    for t in (0.50, 0.84):
        j = _threshold_index(th, t)
        g = pixel_metrics_from_counts(*counts[:, j].sum(0))
        oil = table["klass"] == "oil"
        o = pixel_metrics_from_counts(*counts[oil, j].sum(0))
        report[f"at_{t:.2f}"] = {
            "precision": g["precision"],
            "recall": g["recall"],
            "dice": g["dice"],
            "iou": g["iou"],
            "oil_precision": o["precision"],
            "oil_recall": o["recall"],
        }
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        out / "val_scenes.npz",
        sample_id=table["sample_id"],
        klass=table["klass"],
        counts=table["counts"],
        objects=table["objects"],
        thresholds=table["thresholds"],
        mean=np.array([r["scores"]["mean"] for r in score_rows]),
        top1pct=np.array([r["scores"]["top1pct"] for r in score_rows]),
        connected=np.array([r["scores"]["connected"] for r in score_rows]),
    )
    _log(log_path, "DONE " + json.dumps(report["at_0.50"]))


def _load_classifier_split(split: str, mode: str):
    images, labels = [], []
    for row in iter_split(split):
        img, _ = load_scene(row["path"])
        images.append(prepare_classifier_input(img, mode).half())
        labels.append(SCENE_LABELS[row["klass"]])
    return torch.stack(images), torch.tensor(labels)


def cmd_train_classifier(mode: str, epochs: int, benchmark_only: bool, device: str) -> None:
    cfg = yaml.safe_load((ROOT / "configs/cascade/real_s1_v1.yaml").read_text(encoding="utf-8"))
    out = RUN / f"classifier_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    torch.manual_seed(int(cfg["seed"]))
    np.random.seed(int(cfg["seed"]))
    _log(log_path, f"load TRAIN/VAL classifier tensors mode={mode}")
    train_x, train_y = _load_classifier_split("TRAIN", mode)
    val_x, val_y = _load_classifier_split("VAL", mode)
    model = build_classifier(mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["classifier"]["lr"]), weight_decay=float(cfg["classifier"]["weight_decay"]))
    counts = torch.bincount(train_y, minlength=3).float()
    weights = counts.sum() / (3 * counts.clamp_min(1))
    lossfn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    watch = _watch(log_path, device)
    batch = int(cfg["classifier"]["batch_size"])
    t0 = time.time()
    steps = 0
    try:
        if benchmark_only:
            model.train()
            for xb, yb in zip(train_x.split(batch), train_y.split(batch)):
                if watch:
                    watch.check()
                xb = xb.float().to(device)
                yb = yb.to(device)
                opt.zero_grad()
                loss = lossfn(model(xb), yb)
                loss.backward()
                opt.step()
                steps += 1
                if steps >= 20:
                    break
            elapsed = time.time() - t0
            bench = {
                "mode": mode,
                "steps": steps,
                "seconds": elapsed,
                "steps_per_second": steps / max(elapsed, 1e-6),
                "estimated_epoch_seconds": (len(train_x) / batch) / max(steps / max(elapsed, 1e-6), 1e-6),
                "device": device,
            }
            (out / "throughput.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
            _log(log_path, "THROUGHPUT " + json.dumps(bench))
            return
        history = []
        best = -1.0
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(train_y))
            loss_sum = 0.0
            for inds in perm.split(batch):
                if watch:
                    watch.check()
                xb = train_x[inds].float().to(device)
                yb = train_y[inds].to(device)
                if torch.rand(()) < 0.5:
                    xb = xb.flip(-1)
                if torch.rand(()) < 0.5:
                    xb = xb.flip(-2)
                opt.zero_grad()
                loss = lossfn(model(xb), yb)
                loss.backward()
                opt.step()
                loss_sum += float(loss.item()) * len(inds)
            model.eval()
            preds = []
            with torch.inference_mode():
                for xb in val_x.split(batch):
                    if watch:
                        watch.check()
                    preds.append(model(xb.float().to(device)).softmax(1).cpu().numpy())
            proba = np.concatenate(preds)
            labels = val_y.numpy()
            oil_auc = float(scene_score_auc(labels == 1, proba[:, 1]))
            look_mask = labels != 0
            oil_look = float(scene_score_auc((labels[look_mask] == 1).astype(np.uint8), proba[look_mask, 1]))
            rec = {
                "epoch": epoch,
                "train_loss": loss_sum / len(train_y),
                "val_oil_vs_rest_auc": oil_auc,
                "val_oil_vs_lookalike_auc": oil_look,
                "val_accuracy": float((proba.argmax(1) == labels).mean()),
            }
            history.append(rec)
            _log(log_path, "EPOCH " + json.dumps(rec))
            payload = {"model_state_dict": model.state_dict(), "mode": mode, "epoch": epoch, "config": cfg}
            torch.save(payload, out / "checkpoint_last.pt")
            if oil_look > best:
                best = oil_look
                torch.save(payload, out / "checkpoint_best.pt")
        # TRAIN threshold from the best checkpoint, TRAIN predictions only.
        best_ck = torch.load(out / "checkpoint_best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ck["model_state_dict"])
        model.eval()
        train_proba = []
        with torch.inference_mode():
            for xb in train_x.split(batch):
                train_proba.append(model(xb.float().to(device)).softmax(1).cpu().numpy())
        train_proba = np.concatenate(train_proba)
        fit = fit_oil_threshold(train_y.numpy(), train_proba[:, 1])
        val_proba = []
        with torch.inference_mode():
            for xb in val_x.split(batch):
                val_proba.append(model(xb.float().to(device)).softmax(1).cpu().numpy())
        val_proba = np.concatenate(val_proba)
        result = {"history": history, "train_threshold": fit, "best_val_oil_vs_lookalike_auc": best, "test_evaluated": False}
        (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        np.savez_compressed(out / "val_proba.npz", probabilities=val_proba, labels=val_y.numpy())
        np.savez_compressed(out / "train_proba.npz", probabilities=train_proba, labels=train_y.numpy())
        _log(log_path, "DONE " + json.dumps(fit))
    finally:
        if watch:
            watch.close()


def cmd_cascade(kind: str, mode: str, device: str) -> None:
    ckpt = RUN / f"classifier_{mode}" / "checkpoint_best.pt"
    metrics = json.loads((RUN / f"classifier_{mode}" / "metrics.json").read_text(encoding="utf-8"))
    oil_threshold = float(metrics["train_threshold"]["threshold"])
    out = OUT / f"cascade_{kind}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run.log"
    watch = _watch(log_path, device)
    segmenter = load_s1(device) if kind == "s1" else load_a1b(device)
    refs = load_s1_refs() if kind == "s1" else None
    clf_ck = torch.load(ckpt, map_location=device, weights_only=False)
    clf = build_classifier(mode)
    clf.load_state_dict(clf_ck["model_state_dict"])
    clf.to(device).eval()
    gate_records = {name: [] for name in GATES}
    t0 = time.time()
    try:
        for i, row in enumerate(iter_split("VAL"), start=1):
            if watch:
                watch.check()
            img, mask = load_scene(row["path"])
            prepared = prepare_segmenter_image(img, kind, refs)
            prob = reconstruct_map(segmenter, prepared, device)
            with torch.inference_mode():
                scene = clf(prepare_classifier_input(img, mode)[None].to(device)).softmax(1)[0].cpu().numpy()
            for name in GATES:
                gated = apply_gate(prob, scene, name, oil_threshold=oil_threshold)
                gate_records[name].append(scene_record(row["sample_id"], row["klass"], gated, mask))
            if i % 25 == 0 or i == 386:
                _log(log_path, f"cascade {kind} VAL {i}/386 {time.time() - t0:.0f}s")
    finally:
        if watch:
            watch.close()
    report = {"segmenter": kind, "feature_mode": mode, "oil_threshold": oil_threshold, "test_evaluated": False, "gates": {}}
    for name, records in gate_records.items():
        table = table_from_records(records)
        counts = table["counts"]
        th = table["thresholds"]
        arm = {}
        for t in (0.50, 0.84):
            j = _threshold_index(th, t)
            g = pixel_metrics_from_counts(*counts[:, j].sum(0))
            arm[f"at_{t:.2f}"] = {k: g[k] for k in ("precision", "recall", "dice", "iou")}
        report["gates"][name] = arm
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(log_path, "DONE " + json.dumps(report))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("segmenter-pass")
    p1.add_argument("--kind", choices=("s1", "a1b"), required=True)
    p1.add_argument("--device", choices=("cuda", "cpu"), default=None)
    p2 = sub.add_parser("train-classifier")
    p2.add_argument("--mode", default="vh_vv")
    p2.add_argument("--epochs", type=int, default=6)
    p2.add_argument("--benchmark-only", action="store_true")
    p2.add_argument("--device", choices=("cuda", "cpu"), default=None)
    p3 = sub.add_parser("cascade")
    p3.add_argument("--kind", choices=("s1", "a1b"), required=True)
    p3.add_argument("--mode", default="vh_vv")
    p3.add_argument("--device", choices=("cuda", "cpu"), default=None)
    args = ap.parse_args()
    if args.cmd == "segmenter-pass":
        cmd_segmenter_pass(args.kind, _device(args.device))
    elif args.cmd == "train-classifier":
        cmd_train_classifier(args.mode, args.epochs, args.benchmark_only, _device(args.device))
    else:
        cmd_cascade(args.kind, args.mode, _device(args.device))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ThermalEmergency as exc:
        print(str(exc), flush=True)
        raise SystemExit(3)
