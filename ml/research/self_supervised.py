"""Self-supervised SAR pretraining research stubs (TRAIN-only unlabeled scenes)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SSLMethod(str, Enum):
    MASKED_RECONSTRUCTION = "masked_sar_reconstruction"
    MULTI_VIEW_CONTRASTIVE = "multi_view_contrastive"
    DUAL_POL_CHANNEL = "dual_pol_channel_aware"
    AUGMENTATION_CONSISTENCY = "geom_aug_consistency"


@dataclass
class SSLExperimentSpec:
    method: SSLMethod
    train_scene_ids_path: str
    encoder_checkpoint_out: str
    note: str = "Downstream fine-tuning versioned separately from SSL encoder."