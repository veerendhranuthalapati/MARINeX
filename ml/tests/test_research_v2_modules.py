"""Research V2 modular components — unit + synthetic forward/backward smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.losses.boundary import BoundaryBCELoss
from ml.losses.supcon import SupervisedContrastiveLoss, supervised_contrastive_loss
from ml.models.registry import build_model
from ml.models.research.factory import RESEARCH_VARIANTS, build_research_model
from ml.models.research.output_contract import ModelOutputContract
from ml.models.unet import UNetBaseline
from ml.training.research.contrastive_queue import ContrastiveEmbeddingQueue
from ml.training.research.multitask_loss import MultiTaskLossWeights, ResearchMultiTaskLoss
from ml.data.research.boundary_targets import binary_boundary_map
from ml.research.representation_direction import analyze_embeddings


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_b0_factory_matches_unet_baseline():
    a = build_research_model("B0", in_channels=2, num_classes=1, base_features=32)
    b = UNetBaseline(in_channels=2, num_classes=1, base_features=32)
    assert type(a) is UNetBaseline
    assert _count_params(a) == _count_params(b)
    x = torch.randn(2, 2, 64, 64)
    torch.manual_seed(0)
    a.load_state_dict(b.state_dict())
    assert torch.allclose(a(x), b(x), atol=1e-6)


def test_output_contract_missing_heads_explicit():
    out = ModelOutputContract(segmentation_logits=torch.zeros(1, 1, 4, 4))
    assert out.scene_logits is None
    assert out.contrastive_embedding is None
    out2 = out.with_segmentation_probs()
    assert out2.segmentation_probabilities is not None


def test_m1_contrastive_forward_backward():
    m = build_research_model("M1", in_channels=2, num_classes=1, base_features=16)
    x = torch.randn(2, 2, 64, 64, requires_grad=True)
    out = m(x, return_contract=True)
    assert isinstance(out, ModelOutputContract)
    assert out.contrastive_embedding is not None
    assert out.contrastive_embedding.shape == (2, 128)
    loss = out.contrastive_embedding.sum() + out.segmentation_logits.sum()
    loss.backward()
    assert any(p.grad is not None for p in m.contrastive_head.parameters())


def test_m2_scene_head_disabled_on_crop_without_scene_ids():
    m = build_research_model("M2", in_channels=2, base_features=16)
    x = torch.randn(2, 2, 64, 64)
    out = m(x, return_contract=True)
    assert out.scene_logits is not None
    assert out.scene_logits.shape[-1] == 3


def test_supcon_reference_finite():
    z = torch.randn(8, 32)
    z = torch.nn.functional.normalize(z, dim=1)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    loss = supervised_contrastive_loss(z, y, temperature=0.1)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_supcon_missing_positives_zero_loss():
    z = torch.randn(4, 16)
    z = torch.nn.functional.normalize(z, dim=1)
    y = torch.tensor([0, 1, 2, 3])
    loss = supervised_contrastive_loss(z, y, temperature=0.1)
    assert loss.item() == 0.0


def test_contrastive_queue_rejects_val():
    q = ContrastiveEmbeddingQueue(size=16, dim=8)
    with pytest.raises(ValueError):
        q.enqueue(torch.randn(2, 8), torch.tensor([0, 1]), split_name="VAL")


def test_queue_no_gradient_path():
    q = ContrastiveEmbeddingQueue(size=16, dim=4)
    z = torch.randn(2, 4, requires_grad=True)
    q.enqueue(z, torch.tensor([0, 1]), split_name="TRAIN")
    feats, _ = q.get(z.device)
    assert not feats.requires_grad


def test_multitask_loss_disabled_contrastive_matches_seg_only():
    seg = nn.MSELoss()

    class Wrap(nn.Module):
        def forward(self, logits, targets):
            return seg(logits, targets)

    x = torch.randn(1, 1, 8, 8)
    tgt = torch.randn(1, 1, 8, 8)
    out = ModelOutputContract(segmentation_logits=x)
    mt = ResearchMultiTaskLoss(Wrap(), MultiTaskLossWeights(segmentation=1.0, contrastive=0.0))
    loss, parts = mt(out, tgt)
    assert parts["L_total"] == pytest.approx(parts["L_seg"], rel=1e-5)


def test_boundary_loss_empty_mask():
    loss_fn = BoundaryBCELoss()
    logits = torch.randn(1, 1, 16, 16)
    b = torch.zeros(1, 1, 16, 16)
    assert loss_fn(logits, b).item() == 0.0


def test_boundary_map_from_mask():
    m = np.zeros((8, 8), dtype=np.uint8)
    m[2:6, 2:6] = 1
    b = binary_boundary_map(m)
    assert b.sum() > 0


def test_representation_direction_train_only():
    emb = np.random.randn(30, 8).astype(np.float64)
    lab = np.array([0] * 10 + [1] * 10 + [2] * 10)
    rep = analyze_embeddings(emb, lab, split_name="TRAIN")
    assert "lookalike_minus_oil" in rep.directions
    with pytest.raises(ValueError):
        analyze_embeddings(emb, lab, split_name="VAL")


def test_registry_research_unet_b0():
    m = build_model("research_unet", in_channels=2, num_classes=1, variant_id="B0", base_features=32)
    assert isinstance(m, UNetBaseline)


def test_attention_variant_forward():
    m = build_research_model("M3", in_channels=2, base_features=16)
    x = torch.randn(1, 2, 64, 64)
    out = m(x, return_contract=True)
    assert out.segmentation_logits.shape[-2:] == (64, 64)


@pytest.mark.parametrize("variant", list(RESEARCH_VARIANTS.keys()))
def test_all_variants_build(variant):
    m = build_research_model(variant, in_channels=2, base_features=8)
    m.eval()
    in_ch = 4 if variant == "M6" else 2
    x = torch.randn(2, in_ch, 32, 32)
    if variant == "B0":
        y = m(x)
        assert y.shape == (2, 1, 32, 32)
    else:
        out = m(x, return_contract=True)
        assert out.segmentation_logits is not None


def test_m6_texture_channels_increase_inputs():
    cfg_modules = {"texture": {"enabled": True, "extra_in_channels": 2}}
    m = build_research_model("M6", in_channels=2, base_features=8, modules=cfg_modules)
    x = torch.randn(1, 4, 32, 32)
    out = m(x, return_contract=True)
    assert out.segmentation_logits is not None