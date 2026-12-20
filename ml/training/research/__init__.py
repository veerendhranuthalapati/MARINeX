"""REAL_S1 research programme extensions (V2). Extend real_s1_train; no duplicate trainers."""

from ml.training.research.optim_factory import build_optimizer
from ml.training.research.registry import build_registry_rows, write_registry_csv
from ml.training.research.contrastive_queue import ContrastiveEmbeddingQueue
from ml.training.research.multitask_loss import MultiTaskLossWeights, ResearchMultiTaskLoss

__all__ = [
    "build_optimizer",
    "build_registry_rows",
    "write_registry_csv",
    "ContrastiveEmbeddingQueue",
    "MultiTaskLossWeights",
    "ResearchMultiTaskLoss",
]