"""
Stage D1: wire research models (B0–M12) into real_s1_train without a second framework.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml

from ml.data.research.scene_dataset import preprocessing_hash, scene_label_index
from ml.models.registry import build_model
from ml.models.research.factory import RESEARCH_VARIANTS, build_research_model, build_research_model_from_yaml
from ml.models.research.modular_unet import ModularResearchUNet
from ml.models.research.output_contract import ModelOutputContract
from ml.models.unet import UNetBaseline
from ml.training.research.contrastive_queue import ContrastiveEmbeddingQueue
from ml.training.research.gradient_diag import GradientDiagConfig, maybe_record_gradient_diag
from ml.training.research.multitask_loss import MultiTaskLossWeights, ResearchMultiTaskLoss

CHECKPOINT_CONTRACT_VERSION = "marinex_research_train_v1"


@dataclass
class ResearchTrainConfig:
    variant_id: str = "B0"
    lambda_contrastive: float = 0.0
    lambda_scene: float = 0.0
    lambda_boundary: float = 0.0
    two_view_contrastive: bool = False
    scene_bag_training: bool = False
    crops_per_scene: int = 4
    contrastive_temperature: float = 0.07
    queue_size: int = 4096
    queue_enabled: bool = False
    gradient_diag_every: int = 50
    disabled_notes: Dict[str, str] = None  # type: ignore

    @classmethod
    def from_experiment_cfg(cls, cfg: dict) -> "ResearchTrainConfig":
        rc = cfg.get("research") or {}
        tr = cfg.get("training_research") or {}
        return cls(
            variant_id=str(rc.get("variant_id") or cfg.get("research_variant") or "B0").upper(),
            lambda_contrastive=float(tr.get("lambda_contrastive", rc.get("lambda_contrastive", 0)) or 0),
            lambda_scene=float(tr.get("lambda_scene", rc.get("lambda_scene", 0)) or 0),
            lambda_boundary=float(tr.get("lambda_boundary", 0) or 0),
            two_view_contrastive=bool(tr.get("two_view_contrastive", False)),
            scene_bag_training=bool(tr.get("scene_bag_training", False)),
            crops_per_scene=int(tr.get("crops_per_scene", 4)),
            contrastive_temperature=float(tr.get("contrastive_temperature", 0.07)),
            queue_size=int(tr.get("queue_size", 4096)),
            queue_enabled=bool(tr.get("queue_enabled", False)),
            gradient_diag_every=int(tr.get("gradient_diag_every", 50)),
            disabled_notes=dict(tr.get("disabled_notes") or {}),
        )


def load_research_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data


def resolve_research_dataset_paths(
    research_config: Optional[Path], repo_root: Path
) -> Tuple[Path, Path, str, Optional[dict], Optional[dict]]:
    """Return (manifest_csv, split_json, dataset_version, inventory, gates) for training."""
    manifest = repo_root / "data/manifests/REAL_S1_V1.csv"
    split = repo_root / "data/splits/real_s1_v1_split.json"
    version = "REAL_S1_V1"
    inventory = None
    gates = None
    if research_config and Path(research_config).is_file():
        doc = load_research_yaml(Path(research_config))
        ds = doc.get("dataset") or {}
        if ds.get("manifest"):
            manifest = (repo_root / ds["manifest"]).resolve()
        if ds.get("split_file"):
            split = (repo_root / ds["split_file"]).resolve()
        version = str(ds.get("version") or version)
        inventory = doc.get("inventory")
        gates = doc.get("gates")
        mh = hashlib.sha256(manifest.read_bytes()).hexdigest()
        sh = hashlib.sha256(split.read_bytes()).hexdigest()
        if gates and gates.get("require_v2_manifest_hash") and ds.get("manifest_sha256"):
            if mh != ds["manifest_sha256"]:
                raise ValueError("manifest sha256 mismatch: disk %s != yaml %s" % (mh, ds["manifest_sha256"]))
        if gates and gates.get("require_v2_split_hash") and ds.get("split_sha256"):
            if sh != ds["split_sha256"]:
                raise ValueError("split sha256 mismatch: disk %s != yaml %s" % (sh, ds["split_sha256"]))
    return manifest, split, version, inventory, gates


def merge_research_yaml_into_cfg(base_cfg: dict, yaml_doc: dict) -> dict:
    out = dict(base_cfg)
    model = dict(out.get("model") or {})
    model.update(yaml_doc.get("model") or {})
    if yaml_doc.get("research_variant"):
        model["variant_id"] = yaml_doc["research_variant"]
        model.setdefault("name", "research_unet")
    out["model"] = model
    tr_yaml = yaml_doc.get("training") or {}
    for k in (
        "lr",
        "weight_decay",
        "epochs",
        "batch_size",
        "grad_accumulation",
        "amp",
        "selection",
        "patience",
        "optimizer",
        "optimizer_param_groups",
        "scheduler",
        "dice_mode",
        "pos_weight",
        "tile",
        "crops_per_image",
        "positive_fraction",
        "augment_train",
    ):
        if k in tr_yaml:
            out[k] = tr_yaml[k]
    if yaml_doc.get("research_hypothesis"):
        out["research_hypothesis"] = yaml_doc["research_hypothesis"]
    if yaml_doc.get("screening_architecture_id"):
        out["screening_architecture_id"] = yaml_doc["screening_architecture_id"]
    out["training_research"] = {
        "lambda_contrastive": tr_yaml.get("lambda_contrastive", 0.0),
        "lambda_scene": tr_yaml.get("lambda_scene", 0.0),
        "two_view_contrastive": bool(
            tr_yaml.get("two_view_contrastive",
                         (model.get("modules") or {}).get("contrastive", {}).get("enabled"))
        ),
        "scene_bag_training": bool(
            tr_yaml.get("scene_bag_training",
                         (model.get("modules") or {}).get("scene", {}).get("enabled"))
        ),
        "crops_per_scene": int(tr_yaml.get("crops_per_scene", 4)),
        "queue_enabled": bool(
            tr_yaml.get("queue_enabled",
                         (model.get("modules") or {}).get("contrastive", {}).get("use_queue"))
        ),
        "queue_size": int((model.get("modules") or {}).get("contrastive", {}).get("queue_size", 4096)),
        "gradient_diag_every": int(tr_yaml.get("gradient_diag_every", 50)),
        "disabled_notes": _disabled_component_notes(yaml_doc),
    }
    if yaml_doc.get("thermal_guard"):
        out["thermal_guard"] = dict(yaml_doc["thermal_guard"])
    out["research"] = {
        "variant_id": model.get("variant_id", "B0"),
        "schema": yaml_doc.get("schema", ""),
        "status": yaml_doc.get("status", ""),
    }
    ds = yaml_doc.get("dataset") or {}
    if ds.get("manifest_sha256"):
        out["manifest_sha256_expected"] = ds["manifest_sha256"]
    if ds.get("split_sha256"):
        out["split_sha256_expected"] = ds["split_sha256"]
    out["preprocessing_hash"] = preprocessing_hash()
    return out


def _disabled_component_notes(yaml_doc: dict) -> Dict[str, str]:
    notes = {}
    modules = (yaml_doc.get("model") or {}).get("modules") or {}
    for key in ("boundary", "candidate", "texture", "foundation_adapter"):
        if not modules.get(key, {}).get("enabled"):
            notes[key] = "disabled_in_config"
    if not modules.get("contrastive", {}).get("enabled"):
        notes["contrastive"] = "disabled"
    return notes


def build_model_for_experiment_config(cfg: dict) -> nn.Module:
    model_sec = cfg.get("model") or {}
    name = str(model_sec.get("name", "unet")).lower().replace("-", "_")
    in_ch = int(model_sec.get("in_channels", 2))
    n_cls = int(model_sec.get("num_classes", 1))
    bf = int(model_sec.get("base_features", 32))
    if name in ("unet_plus_plus", "unetpp"):
        return build_model("unet_plus_plus", in_channels=in_ch, num_classes=n_cls, base_features=bf)
    if name == "segformer":
        sf_kwargs: Dict[str, Any] = {}
        if "decoder_dim" in model_sec:
            sf_kwargs["decoder_dim"] = int(model_sec["decoder_dim"])
        if "embed_dims" in model_sec:
            ed = model_sec["embed_dims"]
            sf_kwargs["embed_dims"] = tuple(ed) if isinstance(ed, (list, tuple)) else ed
        return build_model("segformer", in_channels=in_ch, num_classes=n_cls, **sf_kwargs)
    variant = str(
        model_sec.get("variant_id")
        or cfg.get("research_variant")
        or (cfg.get("research") or {}).get("variant_id")
        or "B0"
    ).upper()
    if name == "research_unet" or variant != "B0":
        if variant not in RESEARCH_VARIANTS:
            raise ValueError(
                "Unknown research variant %r (known: %s). No silent fallback to B0."
                % (variant, ", ".join(sorted(RESEARCH_VARIANTS)))
            )
        m = build_research_model_from_yaml(model_sec)
        validate_research_model(m, cfg)
        return m
    return build_model(
        "unet",
        in_channels=int(model_sec.get("in_channels", 2)),
        num_classes=int(model_sec.get("num_classes", 1)),
        base_features=int(model_sec.get("base_features", 32)),
    )


def validate_research_model(model: nn.Module, cfg: dict) -> Dict[str, Any]:
    model_sec = cfg.get("model") or {}
    in_ch = int(model_sec.get("in_channels", 2))
    if isinstance(model, UNetBaseline):
        assert int(getattr(model, "in_channels", in_ch)) == in_ch
        nparams = sum(p.numel() for p in model.parameters())
        return {"variant": "B0", "class": "UNetBaseline", "params": nparams}
    if not isinstance(model, ModularResearchUNet):
        raise TypeError("expected ModularResearchUNet or UNetBaseline")
    x = torch.randn(1, in_ch, 32, 32)
    out = model(x, return_contract=True)
    if not isinstance(out, ModelOutputContract):
        raise TypeError("research forward must return ModelOutputContract")
    if out.segmentation_logits.shape[1] != int(model_sec.get("num_classes", 1)):
        raise ValueError("segmentation channel mismatch")
    rtc = ResearchTrainConfig.from_experiment_cfg(cfg)
    if rtc.lambda_contrastive > 0 and model.contrastive_head is None:
        raise ValueError("lambda_contrastive>0 but contrastive head disabled")
    if rtc.lambda_scene > 0 and model.scene_head is None:
        raise ValueError("lambda_scene>0 but scene head disabled")
    return {
        "variant": model.variant_id,
        "class": "ModularResearchUNet",
        "params": sum(p.numel() for p in model.parameters()),
        "heads": {
            "contrastive": model.contrastive_head is not None,
            "scene": model.scene_head is not None,
            "boundary": model.boundary_head is not None,
        },
    }


def b0_parity_report(
    base_features: int = 32,
    tile: int = 64,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    torch.manual_seed(12345)
    a = build_research_model("B0", in_channels=2, num_classes=1, base_features=base_features)
    b = UNetBaseline(in_channels=2, num_classes=1, base_features=base_features)
    b_state = b.state_dict()
    a_state = a.state_dict()
    if set(a_state) != set(b_state):
        missing = set(b_state) - set(a_state)
        extra = set(a_state) - set(b_state)
        raise AssertionError("state_dict keys differ missing=%s extra=%s" % (missing, extra))
    for k in a_state:
        if a_state[k].shape != b_state[k].shape:
            raise AssertionError("shape mismatch %s" % k)
    a.load_state_dict(b_state)
    x = torch.randn(2, 2, tile, tile)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    ok = torch.allclose(ya, yb, atol=atol, rtol=rtol)
    return {
        "param_count_a": sum(p.numel() for p in a.parameters()),
        "param_count_b": sum(p.numel() for p in b.parameters()),
        "max_abs_diff": float((ya - yb).abs().max().item()),
        "allclose": ok,
        "atol": atol,
        "rtol": rtol,
    }


def create_multitask_loss(seg_loss: nn.Module, cfg: dict) -> ResearchMultiTaskLoss:
    rtc = ResearchTrainConfig.from_experiment_cfg(cfg)
    weights = MultiTaskLossWeights(
        segmentation=1.0,
        contrastive=rtc.lambda_contrastive,
        scene=rtc.lambda_scene,
        boundary=rtc.lambda_boundary,
    )
    return ResearchMultiTaskLoss(
        seg_loss, weights=weights, temperature=rtc.contrastive_temperature
    )


class ResearchTrainHooks:
    """Optional training hooks (TRAIN-only queue, multitask loss, gradient diag)."""

    def __init__(
        self,
        cfg: dict,
        seg_loss: nn.Module,
        device: torch.device,
        dataset_hash: str = "",
    ):
        self.cfg = cfg
        self.rtc = ResearchTrainConfig.from_experiment_cfg(cfg)
        self.device = device
        self.mt_loss = create_multitask_loss(seg_loss, cfg)
        self.queue: Optional[ContrastiveEmbeddingQueue] = None
        if self.rtc.queue_enabled and self.rtc.lambda_contrastive > 0:
            dim = int((cfg.get("model") or {}).get("modules", {}).get("contrastive", {}).get(
                "projection_dim", 128))
            self.queue = ContrastiveEmbeddingQueue(
                size=self.rtc.queue_size, dim=dim, dataset_hash=dataset_hash
            )
        self._grad_cfg = GradientDiagConfig(
            every_n_optimizer_steps=self.rtc.gradient_diag_every
        )
        self._last_diag = None

    @property
    def uses_multitask(self) -> bool:
        return (
            self.rtc.lambda_contrastive > 0
            or self.rtc.lambda_scene > 0
            or self.rtc.lambda_boundary > 0
        )

    def training_forward_loss(
        self,
        model: nn.Module,
        img: torch.Tensor,
        mask: torch.Tensor,
        meta: dict,
        accum: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scene_labels = None
        contrastive_labels = None
        scene_ids_arg = None
        if isinstance(meta.get("scene_label"), torch.Tensor):
            scene_labels = meta["scene_label"].to(self.device)
        if self.rtc.lambda_contrastive > 0:
            contrastive_labels = scene_labels
        if meta.get("scene_ids"):
            # hash scene id strings to long (stable within run)
            scene_ids_arg = torch.tensor(
                [hash(s) % (2**31 - 1) for s in meta["scene_ids"]],
                device=self.device,
                dtype=torch.long,
            )
        if isinstance(model, ModularResearchUNet):
            out = model(img, scene_ids=scene_ids_arg, return_contract=True)
            assert isinstance(out, ModelOutputContract)
            loss, _parts = self.mt_loss(
                out, mask, scene_labels=scene_labels, contrastive_labels=contrastive_labels
            )
            logits = out.segmentation_logits
            if (
                self.queue is not None
                and out.contrastive_embedding is not None
                and contrastive_labels is not None
            ):
                self.queue.clear_if_hash_changed(self.queue.dataset_hash or "")
                self.queue.enqueue(
                    out.contrastive_embedding,
                    contrastive_labels,
                    sample_ids=meta.get("sample_id"),
                    split_name="TRAIN",
                )
            return loss / accum, logits
        logits = model(img)
        loss = self.mt_loss.seg_loss(logits, mask)
        return loss / accum, logits

    def after_optimizer_step(self, model: nn.Module, global_step: int, was_clipped: bool = False):
        snap = maybe_record_gradient_diag(
            model, global_step, self._grad_cfg, was_clipped=was_clipped
        )
        self._last_diag = snap

    def checkpoint_extra(self) -> dict:
        blob = {
            "contract_version": CHECKPOINT_CONTRACT_VERSION,
            "research": asdict(self.rtc),
            "preprocessing_hash": preprocessing_hash(),
        }
        if self.queue is not None:
            blob["contrastive_queue"] = self.queue.state_dict()
        return blob

    def load_checkpoint_extra(self, blob: dict, *, manifest_hash: str, split_hash: str) -> None:
        expect = blob.get("manifest_sha256") or blob.get("dataset_manifest_hash")
        if expect and manifest_hash and expect != manifest_hash:
            raise ValueError("checkpoint manifest hash mismatch — refuse silent resume")
        if self.queue is not None and "contrastive_queue" in blob:
            self.queue.load_state_dict(blob["contrastive_queue"])
            self.queue.clear_if_hash_changed(manifest_hash)


def dry_run_report(
    args,
    exp_cfg: dict,
    manifest_hash: str,
    split_hash: str,
    train_n: int,
    val_n: int,
) -> str:
    rtc = ResearchTrainConfig.from_experiment_cfg(exp_cfg)
    lines = [
        "=== REAL_S1 research dry-run ===",
        "experiment_id: %s" % args.experiment,
        "variant: %s" % rtc.variant_id,
        "model.name: %s" % (exp_cfg.get("model") or {}).get("name"),
        "optimizer: %s (%s)" % (exp_cfg.get("optimizer"), exp_cfg.get("optimizer_param_groups")),
        "lr: %s  weight_decay: %s" % (exp_cfg.get("lr"), exp_cfg.get("weight_decay")),
        "batch_size: %s  grad_accum: %s  effective: %s"
        % (exp_cfg.get("batch_size"), exp_cfg.get("grad_accumulation"),
           exp_cfg.get("effective_batch_size", "?")),
        "active losses: seg=1.0 con=%.4f scene=%.4f boundary=%.4f"
        % (rtc.lambda_contrastive, rtc.lambda_scene, rtc.lambda_boundary),
        "two_view: %s  scene_bag: %s  queue: %s"
        % (rtc.two_view_contrastive, rtc.scene_bag_training, rtc.queue_enabled),
        "manifest_sha256: %s" % manifest_hash,
        "split_sha256: %s" % split_hash,
        "preprocessing_hash: %s" % preprocessing_hash(),
        "TRAIN scenes: %d  VAL scenes: %d" % (train_n, val_n),
        "output_dir: experiments/real_s1/%s" % args.experiment,
        "disabled: %s" % json.dumps(rtc.disabled_notes or {}, sort_keys=True),
        "NO checkpoint will be written (dry-run).",
    ]
    return "\n".join(lines)


def scene_classification_metrics(
    logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 3
) -> Dict[str, Any]:
    pred = logits.argmax(dim=1)
    labels = labels.long()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(labels.cpu(), pred.cpu()):
        cm[int(t), int(p)] += 1
    acc = float((pred == labels).float().mean().item()) if labels.numel() else 0.0
    prec, rec, f1s = [], [], []
    for c in range(num_classes):
        tp = cm[c, c].item()
        fp = cm[:, c].sum().item() - tp
        fn = cm[c, :].sum().item() - tp
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        prec.append(p)
        rec.append(r)
        f1s.append(f1)
    return {
        "scene_accuracy": acc,
        "per_class_precision": prec,
        "per_class_recall": rec,
        "macro_f1": sum(f1s) / max(len(f1s), 1),
        "confusion_matrix": cm.tolist(),
        "confidence_mean": float(torch.softmax(logits, dim=1).max(dim=1).values.mean().item()),
    }


def measure_vram_forward_backward(
    variant: str,
    tile: int = 256,
    batch: int = 2,
    with_queue: bool = False,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"status": "pending", "reason": "CUDA unavailable"}
    device = torch.device("cuda")
    cfg = {
        "model": {"name": "research_unet", "variant_id": variant, "in_channels": 2,
                  "num_classes": 1, "base_features": 32},
        "research": {"variant_id": variant},
        "training_research": {
            "lambda_contrastive": 0.1 if variant == "M1" else 0.0,
            "lambda_scene": 0.2 if variant == "M2" else 0.0,
            "queue_enabled": with_queue,
        },
    }
    torch.cuda.reset_peak_memory_stats()
    m = build_model_for_experiment_config(cfg).to(device)
    x = torch.randn(batch, 2, tile, tile, device=device)
    mask = torch.zeros(batch, 1, tile, tile, device=device)

    class _Seg(nn.Module):
        def forward(self, logits, targets):
            return logits.sum()

    hooks = ResearchTrainHooks(cfg, _Seg(), device)
    import time
    t0 = time.perf_counter()
    loss, _ = hooks.training_forward_loss(m, x, mask, {"scene_label": torch.zeros(batch)}, 1)
    loss.backward()
    dt = time.perf_counter() - t0
    return {
        "status": "ok",
        "variant": variant,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        "forward_backward_s": round(dt, 4),
        "with_queue": with_queue,
    }