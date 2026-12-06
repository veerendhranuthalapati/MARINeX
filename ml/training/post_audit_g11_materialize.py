"""G11: exact C0/C1 argv + VAL subset + CPU crop/tensor fingerprints."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from ml.training.post_audit_campaign import (
    PLAN_PATH,
    c0_train_argv,
    c1_train_argv,
    sha256_file,
)


def _argv_hash(argv: List[str]) -> str:
    return hashlib.sha256("\n".join(argv).encode("utf-8")).hexdigest()


def _flag_map(argv: List[str]) -> Dict[str, str]:
    return {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}


def diff_c0_c1_argv(c0: List[str], c1: List[str]) -> Dict[str, Any]:
    m0, m1 = _flag_map(c0), _flag_map(c1)
    differing = {k: (m0.get(k), m1.get(k)) for k in set(m0) | set(m1) if m0.get(k) != m1.get(k)}
    allowed = set(differing.keys()) <= {"--experiment", "--pos-weight"}
    return {"all_diffs": differing, "allowed_only_experiment_pos_weight": allowed}


def val_subset_fingerprint(repo: Path, data_root: Path) -> Dict[str, Any]:
    try:
        from scripts.real_s1_train import MANIFEST_CSV, SPLIT_JSON, _pick_val_subset, available_rows

        split = json.loads((repo / SPLIT_JSON).read_text(encoding="utf-8"))
        split_map = {sid: "VAL" for sid in split["splits"]["val"]}
        rows = available_rows(repo / MANIFEST_CSV)
        val_rows_all = [r for r in rows if split_map.get(r.sample_id) == "VAL"]
        subset = _pick_val_subset(val_rows_all, 120)
        ids = sorted(r.sample_id for r in subset)
        h = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        return {
            "n": len(ids),
            "sample_ids_sha256": h,
            "ids_head": ids[:5],
            "all_386_fallback_n": len(val_rows_all),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc), "sample_ids_sha256": None}


def _init_weights_sha256_cpu(*, seed: int = 42, base_features: int = 32) -> str:
    from ml.models.registry import build_model

    torch.manual_seed(seed)
    model = build_model("unet", in_channels=2, num_classes=1, base_features=base_features)
    h = hashlib.sha256()
    for key in sorted(model.state_dict().keys()):
        h.update(key.encode("utf-8"))
        h.update(model.state_dict()[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _collate_real_s1(batch: List[Tuple[torch.Tensor, torch.Tensor, dict]]) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    imgs = torch.stack([b[0] for b in batch])
    masks = torch.stack([b[1] for b in batch])
    keys = batch[0][2].keys()
    meta = {k: [b[2][k] for b in batch] for k in keys}
    return imgs, masks, meta


def _tensor_batch_digest(loader: torch.utils.data.DataLoader, *, batches: int = 2) -> Dict[str, Any]:
    h = hashlib.sha256()
    ids: List[str] = []
    seen = 0
    for bi, (img, mask, meta) in enumerate(loader):
        if bi >= batches:
            break
        h.update(img.cpu().numpy().tobytes())
        h.update(mask.cpu().numpy().tobytes())
        for sid in meta.get("sample_id", []):
            ids.append(str(sid))
        seen = bi + 1
    return {
        "batches_hashed": seen,
        "sample_ids": ids,
        "tensor_sha256": h.hexdigest() if ids else None,
    }


def _production_crop_stream(repo: Path, argv: List[str], *, experiment_id: str) -> Dict[str, Any]:
    try:
        from scripts.real_s1_train import MANIFEST_CSV, SPLIT_JSON, RealS1Dataset, available_rows
        from ml.data.real import hard_negatives

        seed = 42
        os.environ.setdefault("MARINEX_SKIP_POSITIVE_PRECOMPUTE", "1")
        split = json.loads((repo / SPLIT_JSON).read_text(encoding="utf-8"))
        split_map = {}
        for sn, ids in split["splits"].items():
            for sid in ids:
                split_map[sid] = sn.upper()
        rows = available_rows(repo / MANIFEST_CSV)
        train_rows = [r for r in rows if split_map.get(r.sample_id) == "TRAIN"]
        flags = _flag_map(argv)
        hn_path = Path(flags["--hard-negative-index"]) if "--hard-negative-index" in flags else None
        hn_origins = {}
        if hn_path and hn_path.is_file():
            train_ids = {r.sample_id for r in train_rows}
            index = hard_negatives.load_index(hn_path)
            hn_origins = hard_negatives.validate_index(
                index,
                split_map,
                {r.sample_id: r.klass for r in rows},
                sha256_file(repo / SPLIT_JSON),
                {r.sample_id: (int(r.height), int(r.width)) for r in rows if r.height and r.width},
                tile=int(flags.get("--tile", 256)),
            )
            hn_origins = {k: v for k, v in hn_origins.items() if k in train_ids}
        ds = RealS1Dataset(
            train_rows,
            ["TRAIN"],
            split_map=split_map,
            augment=True,
            tile=int(flags.get("--tile", 256)),
            crops_per_image=int(flags.get("--crops", 4)),
            positive_fraction=float(flags.get("--positive-fraction", 0.5)),
            seed=seed,
            hard_negative_fraction=float(flags.get("--hard-negative-fraction", 0.5)),
            hard_negative_origins=hn_origins,
            brightness_db=float(flags.get("--brightness-db", 0)),
            worker_seed_fix=True,
        )
        ds.set_epoch(1)
        torch.manual_seed(seed)
        # Production constructs the encoder before the shuffled loader.
        from ml.models.registry import build_model
        build_model("unet", in_channels=2, num_classes=1,
                    base_features=int(flags.get("--base-features", 32)))
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=2,
            shuffle=True,
            num_workers=0,
            collate_fn=_collate_real_s1,
        )
        digest = _tensor_batch_digest(loader, batches=2)
        digest["experiment_id"] = experiment_id
        digest["dataset_n"] = len(ds.items)
        pw = flags.get("--pos-weight", "-1")
        digest["pos_weight_argv"] = pw
        if not digest.get("tensor_sha256"):
            digest["error"] = "empty crop stream"
        return digest
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc), "tensor_sha256": None, "experiment_id": experiment_id}


def build_g11_materialization(repo: Path) -> Dict[str, Any]:
    root = repo.resolve()
    dr = os.environ.get("MARINEX_DATA_ROOT", "").strip()
    data_root = Path(dr).expanduser() if dr else Path.home() / "marinex_data"
    hn = data_root / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    c0 = c0_train_argv(root, hn)
    c1 = c1_train_argv(root, hn)
    diff = diff_c0_c1_argv(c0, c1)
    c0_crop = _production_crop_stream(root, c0, experiment_id="2026-12-02_control_pw_auto_seed42")
    c1_crop = _production_crop_stream(root, c1, experiment_id="2026-12-02_pw30_seed42")
    identical = (
        c0_crop.get("tensor_sha256")
        and c1_crop.get("tensor_sha256")
        and c0_crop["tensor_sha256"] == c1_crop["tensor_sha256"]
        and not c0_crop.get("error")
        and not c1_crop.get("error")
    )
    plan_path = root / PLAN_PATH
    return {
        "schema_version": "g11_launch_materialization_v1",
        "c0_argv": c0,
        "c1_argv": c1,
        "c0_argv_sha256": _argv_hash(c0),
        "c1_argv_sha256": _argv_hash(c1),
        "argv_diff": diff,
        "only_pos_weight_differs": diff["allowed_only_experiment_pos_weight"],
        "pos_weight_pair": {"c0": "-1", "c1": "30"},
        "val_epoch_subset_120": val_subset_fingerprint(root, data_root),
        "all_386_val_fallback": {
            "explicit": True,
            "when": "val-full-on-best promotes a new best epoch",
            "cost_note": "full 386-scene VAL on final-best only (not every epoch)",
        },
        "hard_negative_index_sha256": sha256_file(hn) if hn.is_file() else None,
        "experiment_plan_sha256": sha256_file(plan_path) if plan_path.is_file() else None,
        "init_weights_sha256_seed42_cpu": _init_weights_sha256_cpu(),
        "train_crop_digest": {
            "c0": c0_crop,
            "c1": c1_crop,
            "identical_except_pos_weight": identical,
        },
    }
