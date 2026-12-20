"""
Research U-Net wrapper: optional heads without altering disabled-mode weight layout.

When ``ResearchModuleConfig.uses_research_wrapper()`` is False, callers should use
plain ``UNetBaseline`` (B0 parity).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ml.models.research.attention import GlobalContextPPM, SCAGBlock, SqueezeExcitation, SpatialAttention
from ml.models.research.config import ResearchModuleConfig
from ml.models.research.heads import BoundaryHead, ContrastiveProjectionHead, LightweightCandidateHead, SceneClassificationHead
from ml.models.research.output_contract import ModelOutputContract
from ml.models.unet import UNetBaseline


class ModularResearchUNet(nn.Module):
    def __init__(self, cfg: ResearchModuleConfig):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.in_channels
        if cfg.texture.enabled and cfg.texture.extra_in_channels:
            in_ch = cfg.in_channels + cfg.texture.extra_in_channels
        self.backbone = UNetBaseline(
            in_channels=in_ch,
            num_classes=cfg.num_seg_classes,
            base_features=cfg.base_features,
        )
        bf = cfg.base_features
        bneck_ch = bf * 16

        att = cfg.attention
        self._enc_att = nn.ModuleDict()
        if att.channel:
            for name, ch in (("e1", bf), ("e2", bf * 2), ("e3", bf * 4), ("e4", bf * 8)):
                self._enc_att[name] = SqueezeExcitation(ch)
        if att.spatial:
            for name, ch in (("s3", bf * 4), ("s4", bf * 8)):
                self._enc_att[name] = SpatialAttention()
        if att.combined_scag:
            self._enc_att["scag_bneck"] = SCAGBlock(bneck_ch, use_channel=True, use_spatial=True)

        self._context = None
        if cfg.multi_scale_context:
            self._context = GlobalContextPPM(bneck_ch, bneck_ch)
        elif att.global_context == "ppm":
            self._context = GlobalContextPPM(bneck_ch, bneck_ch)

        self.contrastive_head = None
        if cfg.contrastive.enabled:
            self.contrastive_head = ContrastiveProjectionHead(
                bneck_ch, hidden_dim=cfg.contrastive.hidden_dim, out_dim=cfg.contrastive.projection_dim
            )

        self.scene_head = None
        if cfg.scene.enabled:
            self.scene_head = SceneClassificationHead(
                bneck_ch,
                num_classes=cfg.scene.num_classes,
                dropout=cfg.scene.dropout,
                pooling=cfg.scene.pooling,
            )

        self.boundary_head = None
        if cfg.boundary.enabled:
            self.boundary_head = BoundaryHead(bf)

        self.candidate_head = None
        if cfg.candidate.enabled:
            self.candidate_head = LightweightCandidateHead(bf * 4, num_classes=cfg.candidate.num_classes)

        self.model_name = "ModularResearchUNet"
        self.variant_id = cfg.variant_id
        self.in_channels = cfg.in_channels
        self.num_classes = cfg.num_seg_classes

    def _apply_encoder_attention(self, stage: str, x: torch.Tensor) -> torch.Tensor:
        key = "e" + stage[-1] if stage.startswith("enc") else stage
        if key in self._enc_att:
            x = self._enc_att[key](x)
        if stage == "enc3" and "s3" in self._enc_att:
            x = self._enc_att["s3"](x)
        if stage == "enc4" and "s4" in self._enc_att:
            x = self._enc_att["s4"](x)
        return x

    def encode_with_options(self, x: torch.Tensor):
        x1 = self.backbone.inc(x)
        x1 = self._apply_encoder_attention("enc1", x1)
        x2 = self.backbone.down1(x1)
        x2 = self._apply_encoder_attention("enc2", x2)
        x3 = self.backbone.down2(x2)
        x3 = self._apply_encoder_attention("enc3", x3)
        x4 = self.backbone.down3(x3)
        x4 = self._apply_encoder_attention("enc4", x4)
        x5 = self.backbone.down4(x4)
        if "scag_bneck" in self._enc_att:
            x5 = self._enc_att["scag_bneck"](x5)
        if self._context is not None:
            x5 = self._context(x5)
        return x1, x2, x3, x4, x5

    def forward(
        self,
        x: torch.Tensor,
        scene_ids: Optional[torch.Tensor] = None,
        return_contract: bool = True,
    ) -> ModelOutputContract | torch.Tensor:
        x1, x2, x3, x4, x5 = self.encode_with_options(x)
        seg_logits = self.backbone.decode(x1, x2, x3, x4, x5)

        if not return_contract:
            return seg_logits

        out = ModelOutputContract(segmentation_logits=seg_logits)
        scene_emb = torch.nn.functional.adaptive_avg_pool2d(x5, 1).flatten(1)
        out.scene_embedding = scene_emb

        if self.contrastive_head is not None:
            out.contrastive_embedding = self.contrastive_head(x5)
        if self.scene_head is not None:
            out.scene_logits = self.scene_head(x5 if scene_ids is None else scene_emb, scene_ids=scene_ids)
        if self.boundary_head is not None:
            out.boundary_logits = self.boundary_head(x1)
        if self.candidate_head is not None:
            cls_logits, obj = self.candidate_head(x3)
            out.candidate_logits = cls_logits
            out.candidate_scores = obj
            out.auxiliary_features["candidate_supervision_mode"] = self.cfg.candidate.supervision_mode

        return out.with_segmentation_probs()

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            contract = self.forward(x, return_contract=True)
            assert isinstance(contract, ModelOutputContract)
            return contract.segmentation_probabilities

    def save_weights(self, path: str, extra_meta: Optional[Dict[str, Any]] = None):
        import json
        import os

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = dict(extra_meta or {})
        meta["variant_id"] = self.variant_id
        meta["research_config"] = self.cfg.__dict__
        torch.save(
            {
                "model_name": self.model_name,
                "variant_id": self.variant_id,
                "in_channels": self.in_channels,
                "num_classes": self.num_classes,
                "state_dict": self.state_dict(),
                "metadata": meta,
            },
            path,
        )