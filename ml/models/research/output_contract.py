"""
Structured forward outputs for MARINeX research models.

Missing heads are explicitly ``None`` — never fabricated tensors.
Segmentation tensors remain compatible with ``real_s1_train`` / ``real_s1_val``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class ModelOutputContract:
    segmentation_logits: Optional[torch.Tensor] = None
    segmentation_probabilities: Optional[torch.Tensor] = None
    scene_logits: Optional[torch.Tensor] = None
    scene_probabilities: Optional[torch.Tensor] = None
    scene_embedding: Optional[torch.Tensor] = None
    contrastive_embedding: Optional[torch.Tensor] = None
    candidate_logits: Optional[torch.Tensor] = None
    candidate_boxes: Optional[torch.Tensor] = None
    candidate_scores: Optional[torch.Tensor] = None
    candidate_class_probabilities: Optional[torch.Tensor] = None
    boundary_logits: Optional[torch.Tensor] = None
    auxiliary_features: Dict[str, Any] = field(default_factory=dict)

    def segmentation_logits_or_raise(self) -> torch.Tensor:
        if self.segmentation_logits is None:
            raise RuntimeError("segmentation_logits not produced by this model variant")
        return self.segmentation_logits

    def as_legacy_logits(self) -> torch.Tensor:
        """Drop-in for trainers that expect raw U-Net logits."""
        return self.segmentation_logits_or_raise()

    def with_segmentation_probs(self) -> "ModelOutputContract":
        if self.segmentation_logits is not None and self.segmentation_probabilities is None:
            self.segmentation_probabilities = torch.sigmoid(self.segmentation_logits)
        if self.scene_logits is not None and self.scene_probabilities is None:
            self.scene_probabilities = torch.softmax(self.scene_logits, dim=-1)
        return self

    def active_heads(self) -> List[str]:
        heads = []
        for name in (
            "segmentation_logits",
            "scene_logits",
            "contrastive_embedding",
            "candidate_logits",
            "boundary_logits",
        ):
            if getattr(self, name) is not None:
                heads.append(name)
        return heads


def empty_model_output() -> ModelOutputContract:
    return ModelOutputContract()