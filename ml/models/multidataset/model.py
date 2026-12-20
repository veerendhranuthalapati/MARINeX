"""Multi-task SAR model. Each batch activates only the heads its labels support."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.multidataset.detection import CenterCellDetector
from ml.models.multidataset.mil import SpatialAttentionMIL
from ml.models.research.heads import ContrastiveProjectionHead
from ml.models.research.output_contract import ModelOutputContract
from ml.data.multidataset.modality_adapters import ModalityStem


class _Block(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.skip = _Block(channels, channels)
        self.down = nn.Sequential(nn.MaxPool2d(2), _Block(channels, channels * 2))

    def forward(self, x: torch.Tensor):
        skip = self.skip(x)
        deep = self.down(skip)
        return skip, deep


class MultiTaskSARModel(nn.Module):
    def __init__(
        self,
        modalities: Dict[str, int],
        *,
        width: int = 8,
        share_encoder: bool = True,
        scene_ontologies: Optional[Dict[str, int]] = None,
        enable_segmentation: bool = True,
        enable_mil: bool = True,
        enable_detection: bool = True,
        enable_contrastive: bool = False,
    ):
        super().__init__()
        self.share_encoder = share_encoder
        self.stems = nn.ModuleDict({
            name: ModalityStem(name, width) for name in modalities
        })
        if share_encoder:
            self.encoder = CompactEncoder(width)
            self.encoders = None
        else:
            self.encoder = None
            self.encoders = nn.ModuleDict({name: CompactEncoder(width) for name in modalities})
        deep_ch = width * 2
        self.seg_proj = nn.Conv2d(deep_ch, width, kernel_size=1) if enable_segmentation else None
        self.seg_head = nn.Conv2d(width * 2, 1, kernel_size=1) if enable_segmentation else None
        self.scene_heads = nn.ModuleDict({
            name: nn.Linear(deep_ch, n_classes)
            for name, n_classes in (scene_ontologies or {}).items()
        })
        self.mil = SpatialAttentionMIL(deep_ch) if enable_mil else None
        self.detector = CenterCellDetector(deep_ch) if enable_detection else None
        self.contrastive = ContrastiveProjectionHead(deep_ch) if enable_contrastive else None

    def encode(self, x: torch.Tensor, modality: str):
        stem = self.stems[modality](x)
        if self.share_encoder:
            return self.encoder(stem)
        return self.encoders[modality](stem)

    def forward(
        self,
        x: torch.Tensor,
        modality: str,
        active_tasks: Iterable[str],
        scene_ontology: Optional[str] = None,
    ) -> ModelOutputContract:
        tasks = set(active_tasks)
        skip, deep = self.encode(x, modality)
        out = ModelOutputContract()
        if "segmentation" in tasks and self.seg_head is not None:
            up = F.interpolate(self.seg_proj(deep), size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out.segmentation_logits = self.seg_head(torch.cat([skip, up], dim=1))
        if "scene" in tasks and scene_ontology is not None and scene_ontology in self.scene_heads:
            pooled = F.adaptive_avg_pool2d(deep, 1).flatten(1)
            out.scene_logits = self.scene_heads[scene_ontology](pooled)
        if "mil" in tasks and self.mil is not None:
            logit, weights = self.mil(deep)
            out.auxiliary_features["mil_logit"] = logit
            out.auxiliary_features["mil_attention"] = weights
        if "detection" in tasks and self.detector is not None:
            obj, box = self.detector(deep)
            out.candidate_scores = obj
            out.candidate_boxes = box
        if "contrastive" in tasks and self.contrastive is not None:
            out.contrastive_embedding = self.contrastive(deep)
        return out
