"""Read-only full-VAL evaluation of a saved REAL_S1 checkpoint.

    python scripts/real_s1_eval_checkpoint.py --experiment full_20261105_slow_seed42 \
        --checkpoint checkpoint_best.pt

Uses exactly the trainer's ``full_val_evaluate`` + ``ml/evaluation/real_s1_val``
(the protocol every future model selection uses), on ALL VAL scenes. Never
writes into experiments/ and never loads TEST / LOCKED_TEST. Output:
reports/real_s1_eval/<experiment>/<checkpoint stem>/{scenes.npz, summary.json}.
GPU safety is inherited from configs/gpu_safety.yaml; after an emergency stop
(exit 3) rerunning the same command resumes from the per-scene partial log.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation import real_s1_val  # noqa: E402
from ml.utils.gpu_safety import (THERMAL_EXIT_CODE, GpuSafetyWatcher,  # noqa: E402
                                 ThermalEmergency, load_policy)


def _load_trainer():
    spec = importlib.util.spec_from_file_location("real_s1_train", ROOT / "scripts" / "real_s1_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--checkpoint", required=True, help="file name under checkpoints/")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--eval-chunk-size", type=int, default=4)
    ap.add_argument("--eval-sync-every", type=int, default=2)
    ap.add_argument("--eval-cooldown-ms", type=int, default=200)
    ap.add_argument("--pause-c", type=float, default=None)
    ap.add_argument("--resume-c", type=float, default=None)
    ap.add_argument("--emergency-c", type=float, default=None)
    args = ap.parse_args()

    rst = _load_trainer()
    ck_path = ROOT / rst.EXPERIMENTS_DIR / args.experiment / "checkpoints" / args.checkpoint
    if not ck_path.exists():
        raise SystemExit("no checkpoint %s" % ck_path)
    out_dir = ROOT / "reports" / "real_s1_eval" / args.experiment / Path(args.checkpoint).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    sha_before = _sha256(ck_path)

    rows = rst.available_rows(rst.MANIFEST_CSV)
    split_data = json.loads(rst.SPLIT_JSON.read_text(encoding="utf-8"))
    split_map = {sid: name.upper() for name, ids in split_data["splits"].items() for sid in ids}
    val_rows = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
    n_val = sum(1 for s in split_map.values() if s == "VAL")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)  # own trusted file
    base = int(ck.get("config", {}).get("model", {}).get("base_features", 32))
    model = rst.build_model("unet", in_channels=2, num_classes=1, base_features=base)
    model.load_state_dict(ck["model_state_dict"])
    model.to(dev).eval()

    log_path = out_dir / "eval.log"

    def log(m):
        print(m, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(m + "\n")

    watcher = None
    if dev == "cuda":
        watcher = GpuSafetyWatcher(load_policy(pause_c=args.pause_c, resume_c=args.resume_c,
                                               emergency_stop_c=args.emergency_c), log=log)
    log("eval %s/%s epoch=%s on %d VAL scenes (device %s)"
        % (args.experiment, args.checkpoint, ck.get("epoch"), len(val_rows), dev))
    pacing = {"chunk_size": args.eval_chunk_size, "sync_every": args.eval_sync_every,
              "cooldown_s": args.eval_cooldown_ms / 1000.0}
    t0 = time.time()
    try:
        table, val_loss, secs = rst.full_val_evaluate(
            model, val_rows, split_map, tile=int(ck.get("config", {}).get("tile", 256)),
            device=dev, eval_pacing=pacing, throttle=watcher.check if watcher else None,
            dice_mode="positive_only", partial_path=out_dir / "partial.jsonl", log=log,
            expected_scenes=n_val)
    except ThermalEmergency as exc:
        log("THERMAL EMERGENCY STOP: %s (rerun to resume)" % exc)
        return THERMAL_EXIT_CODE
    finally:
        if watcher:
            watcher.close()
    real_s1_val.save_table(table, out_dir / "scenes.npz")
    summ = real_s1_val.summarize(table, n_boot=args.bootstrap, seed=42)
    sha_after = _sha256(ck_path)
    if sha_after != sha_before:
        raise SystemExit("checkpoint changed during evaluation?! %s" % ck_path)
    summ.update({"experiment": args.experiment, "checkpoint": args.checkpoint,
                 "checkpoint_sha256": sha_before, "checkpoint_epoch": ck.get("epoch"),
                 "recorded_selection_metric": {"best_val_dice": ck.get("best_val_dice"),
                                               "best_epoch": ck.get("best_epoch"),
                                               "selection": ck.get("config", {}).get("selection",
                                                                                     "legacy_val_dice")},
                 "val_loss_diag_positive_only_dice": round(val_loss, 6),
                 "elapsed_s": round(time.time() - t0, 1),
                 "thermal": watcher.stats() if watcher else None})
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    (out_dir / "partial.jsonl").unlink(missing_ok=True)
    log("wrote %s\n%s" % (out_dir / "summary.json", real_s1_val.headline(summ)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
