"""Rebuild missing TRAIN-only blob geometry and measured crop-count tables.

Original CSVs are read-only. Each completed TRAIN scene is durable/resumable.
No VAL/TEST image is loaded. This is preparation, not the queued a2 VAL eval.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from ml.training.retrain_runtime import JobLock, Heartbeat, atomic_json, keep_awake
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    with JobLock(ROOT/"experiments/real_s1/.retrain_v2_gpu.lock", "retrain_v2_prepare_sampling.py"):
        heartbeat = Heartbeat(out.parent/"sampling_preparation", "eval").start()
        keep_awake()
        try:
            prepare(out, heartbeat)
        finally:
            heartbeat.close(); keep_awake(False)


def prepare(out, heartbeat):
    import cv2
    import numpy as np
    import torch
    from ml.data.real.dataset import available_rows, stable_tile_meta, tile_coords, RealS1Dataset, load_npz_member
    from ml.data.real.retrain_sampling import train_zero_blobs, sha256
    from ml.training.retrain_runtime import atomic_json
    from ml.utils.gpu_safety import GpuSafetyWatcher, load_policy
    from scripts import blob_feasibility as bf
    from scripts.real_s1_train import evaluate_split

    dr = Path(os.environ["MARINEX_DATA_ROOT"])
    blob_path = dr/"_blob_feas/shortcut/blobs_oil_all.csv"
    split_path = ROOT/"data/splits/real_s1_v1_split.json"
    split_map = stable_tile_meta([], split_path)
    rows = [r for r in available_rows(ROOT/"data/manifests/REAL_S1_V1.csv") if split_map.get(r.sample_id) == "TRAIN"]
    assert all("13761290" not in str(r.source_record_id) for r in rows) if rows and hasattr(rows[0], "source_record_id") else True
    blobs, counts = train_zero_blobs(blob_path, split_map)
    print("TRAIN blob counts", counts, flush=True)
    wanted = defaultdict(dict)
    for blob in blobs:
        wanted[blob["sample_id"]][int(blob["blob_id"])] = blob
    hn_path = dr/"processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    hn = json.loads(hn_path.read_text())
    assert hn["split_sha256"] == sha256(split_path)
    assert all(split_map.get(s) == "TRAIN" for s in hn["windows"])
    stats_path = ROOT/"reports/real_s1_a2/hn_index_stats.json"
    stats = json.loads(stats_path.read_text())
    assert stats["index_sha256"] == sha256(hn_path)
    look = stats["per_image"]["lookalike"]
    assert all(split_map.get(r["sample_id"]) == "TRAIN" for r in look)
    assert {r["sample_id"] for r in look} == {r.sample_id for r in rows if r.klass == "lookalike"}
    look.sort(key=lambda r: (-r["dark_block_fraction"], r["sample_id"]))
    top = {r["sample_id"] for r in look[:len(look)//2]}
    out.parent.mkdir(parents=True, exist_ok=True)
    progress = out.with_suffix(".scenes.jsonl")
    scenes = {}
    if progress.exists():
        for line in progress.read_text().splitlines():
            rec = json.loads(line)
            assert split_map.get(rec["sample_id"]) == "TRAIN"
            scenes[rec["sample_id"]] = rec
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    safety = GpuSafetyWatcher(load_policy(), events_path=out.parent/"sampling_preparation/thermal_events.jsonl") if device.type == "cuda" else None
    try:
        for i, row in enumerate(rows):
            sid = row.sample_id
            if sid in scenes:
                continue
            assert split_map[sid] == "TRAIN" and "13761290" not in sid
            heartbeat.update(scenes_done=len(scenes), step=i)
            started = time.perf_counter()
            if str(row.image_abs_path).endswith(".npz"):
                mask = load_npz_member(row.image_abs_path, "mask.npy", dtype=np.uint8)
            else:
                _, mask = bf._load_pair(row)
            if mask is None:
                raise ValueError("TRAIN mask failed to load: " + sid)
            h, w = mask.shape
            blob_union = np.zeros((h,w), dtype=bool)
            if sid in wanted:
                if model is None:
                    model, _, _, _, _ = bf.load_run("20261105_a2_hardneg_seed42")
                if safety: safety.check()
                img, measured_mask = bf._load_pair(row)
                assert img is not None and np.array_equal(mask, measured_mask)
                # Match the original extraction batching and component labeling.
                probs = bf.stitch_probs(model, img, 256, device)
                num, labels = cv2.connectedComponents((probs >= .30).astype(np.uint8), connectivity=8)
                areas = np.bincount(labels.ravel(), minlength=num)
                for lid, blob in wanted[sid].items():
                    if lid >= num or int(areas[lid]) != int(blob["area"]):
                        actual = int(areas[lid]) if lid < num else None
                        raise ValueError(f"Cannot reproduce measured blob {sid}/{lid}: expected area={blob['area']} actual={actual}; refusing invented coordinates")
                    component = labels == lid
                    if np.any(component & (mask > 0)):
                        raise ValueError("Previously zero-overlap TRAIN blob now overlaps oil")
                    blob_union |= component
            def record(y,x):
                return [int(y),int(x),int((mask[y:y+256,x:x+256]>0).sum()),bool(blob_union[y:y+256,x:x+256].any())]
            rec = dict(sample_id=sid, split="TRAIN", klass=row.klass, height=h, width=w,
                       positive=[record(y,x) for y,x in RealS1Dataset._positive_origins(mask)],
                       hard_negative=[record(y,x) for y,x in hn["windows"].get(sid,[])],
                       uniform=[record(y,x) for y,_,x,_ in tile_coords(h,w,256)],
                       dark_top_half=sid in top, seconds=time.perf_counter()-started,
                       reconstructed_unique_blobs=len(wanted.get(sid,{})))
            with progress.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec)+"\n"); fh.flush(); os.fsync(fh.fileno())
            scenes[sid] = rec
            print(f"prepared {len(scenes)}/{len(rows)} {sid} {rec['seconds']:.2f}s", flush=True)
        atomic_json(out, dict(complete=True, blob_csv_sha256=sha256(blob_path), split_sha256=sha256(split_path),
                             hard_negative_index_sha256=sha256(hn_path), scenes=scenes, blob_counts=counts,
                             dark_fraction_definition="TRAIN dark_block_fraction, dark_v1; top half, sample_id tie break",
                             tile=256, clip=[-50,10]))
        print("DONE sampling preparation", out, flush=True)
    finally:
        if safety: safety.close()


if __name__ == "__main__":
    main()
