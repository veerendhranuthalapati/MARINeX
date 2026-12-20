"""Stage D1 trainer + research factory integration (synthetic; no full training)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.data.real.dataset import available_rows
from ml.data.research.scene_dataset import (
    SCENE_CLASS_TO_INDEX,
    scene_label_index,
    two_view_collate,
)
from ml.models.research.factory import build_research_model
from ml.models.research.modular_unet import ModularResearchUNet
from ml.models.unet import UNetBaseline
from ml.training.research.contrastive_queue import ContrastiveEmbeddingQueue
from ml.training.research.multitask_loss import MultiTaskLossWeights, ResearchMultiTaskLoss
from ml.training.research.trainer_integration import (
    ResearchTrainHooks,
    b0_parity_report,
    build_model_for_experiment_config,
    create_multitask_loss,
    dry_run_report,
    load_research_yaml,
    merge_research_yaml_into_cfg,
    scene_classification_metrics,
)


def test_b0_strict_parity():
    rep = b0_parity_report(base_features=32, tile=64, atol=1e-5)
    assert rep["allclose"] is True
    assert rep["param_count_a"] == rep["param_count_b"]


def test_unknown_variant_raises():
    with pytest.raises(ValueError, match="Unknown research variant"):
        build_research_model("M99")


def test_m1_forward_contract():
    m = build_research_model("M1", in_channels=2, base_features=16)
    out = m(torch.randn(2, 2, 32, 32), return_contract=True)
    assert out.contrastive_embedding.shape == (2, 128)
    assert out.scene_logits is None


def test_m2_scene_logits():
    m = build_research_model(
        "M2", in_channels=2, base_features=16,
        modules={"scene": {"enabled": True, "pooling": "attention"}},
    )
    out = m(torch.randn(2, 2, 32, 32), return_contract=True)
    assert out.scene_logits is not None
    assert out.scene_logits.shape[-1] == 3


def test_queue_train_only_and_resume():
    q = ContrastiveEmbeddingQueue(size=8, dim=4, dataset_hash="h1")
    q.enqueue(torch.randn(2, 4), torch.tensor([0, 0]), split_name="TRAIN")
    st = q.state_dict()
    q2 = ContrastiveEmbeddingQueue(size=8, dim=4)
    q2.load_state_dict(st)
    assert q2.filled == q.filled
    with pytest.raises(ValueError):
        q.enqueue(torch.randn(1, 4), torch.tensor([1]), split_name="VAL")


def test_multitask_inactive_contrastive_zero():
    class S(nn.Module):
        def forward(self, a, b):
            return (a - b).abs().mean()

    mt = ResearchMultiTaskLoss(S(), MultiTaskLossWeights(contrastive=0.0))
    from ml.models.research.output_contract import ModelOutputContract
    x = torch.randn(1, 1, 4, 4)
    out = ModelOutputContract(segmentation_logits=x, contrastive_embedding=torch.randn(1, 8))
    loss, parts = mt(out, x, contrastive_labels=torch.tensor([0]))
    assert parts["contrastive_active"] is False
    assert parts["L_contrastive"] == 0.0


def test_research_hooks_batch_two_physical():
    cfg = {
        "model": {"name": "research_unet", "variant_id": "M1", "in_channels": 2, "num_classes": 1,
                  "base_features": 16, "modules": {"contrastive": {"enabled": True}}},
        "research": {"variant_id": "M1"},
        "training_research": {"lambda_contrastive": 0.1, "queue_enabled": True, "queue_size": 64},
    }
    m = build_model_for_experiment_config(cfg)

    class Seg(nn.Module):
        def forward(self, logits, targets):
            return logits.mean()

    hooks = ResearchTrainHooks(cfg, Seg(), torch.device("cpu"), dataset_hash="abc")
    img = torch.randn(2, 2, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    meta = {"scene_label": torch.tensor([0, 0]), "sample_id": ["a", "b"], "split": ["TRAIN", "TRAIN"]}
    loss, logits = hooks.training_forward_loss(m, img, mask, meta, accum=1)
    assert loss.ndim == 0
    assert logits.shape[0] == 2
    assert hooks.queue is not None and hooks.queue.filled >= 2


def test_scene_metrics():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    labels = torch.tensor([0, 1])
    m = scene_classification_metrics(logits, labels)
    assert m["scene_accuracy"] == 1.0
    assert len(m["confusion_matrix"]) == 3


def test_locked_test_excluded_from_available_rows():
    manifest = ROOT / "data/manifests/REAL_S1_V1.csv"
    if not manifest.exists():
        pytest.skip("manifest missing")
    rows = available_rows(manifest, include_locked_test=False)
    assert all("13761290" not in r.sample_id for r in rows)


def test_dry_run_cli_no_training(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(tmp_path / "empty_data"))
    cfg = ROOT / "configs/training/research/m1_supcon.yaml"
    if not cfg.exists():
        pytest.skip("m1 config missing")
    py = ROOT / ".venv312" / "Scripts" / "python.exe"
    if not py.exists():
        py = Path(sys.executable)
    r = subprocess.run(
        [str(py), str(ROOT / "scripts/real_s1_train.py"),
         "--experiment", "d1_dry_run_gate",
         "--research-config", str(cfg),
         "--dry-run-research"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "NO checkpoint" in r.stdout
    assert "variant: M1" in r.stdout


def test_yaml_merge():
    y = load_research_yaml(ROOT / "configs/training/research/m2_scene_mil.yaml")
    merged = merge_research_yaml_into_cfg({"model": {"name": "unet"}}, y)
    assert merged["model"]["variant_id"] == "M2"
    assert merged["training_research"]["lambda_scene"] == 0.2


def test_scene_class_map():
    assert scene_label_index("oil") == SCENE_CLASS_TO_INDEX["OIL"]
    assert scene_label_index("no_oil") == SCENE_CLASS_TO_INDEX["CLEAN_SEA"]


def test_checkpoint_extra_contains_queue():
    cfg = {
        "model": {"name": "research_unet", "variant_id": "M1", "modules": {"contrastive": {"enabled": True}}},
        "research": {"variant_id": "M1"},
        "training_research": {"lambda_contrastive": 0.1, "queue_enabled": True, "queue_size": 16},
    }

    class S(nn.Module):
        def forward(self, a, b):
            return a.mean()

    hooks = ResearchTrainHooks(cfg, S(), torch.device("cpu"), dataset_hash="h")
    extra = hooks.checkpoint_extra()
    assert extra["contract_version"]
    assert "contrastive_queue" in extra