"""
Cross-batch embedding memory for supervised contrastive learning.

Stores detached TRAIN embeddings only. Never accepts VAL/TEST splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


@dataclass
class ContrastiveEmbeddingQueue:
    size: int
    dim: int
    split_allowed: str = "TRAIN"
    dataset_hash: str = ""
    pointers: int = 0
    filled: int = 0
    features: torch.Tensor = field(init=False)
    labels: torch.Tensor = field(init=False)
    sample_ids: list = field(default_factory=list)

    def __post_init__(self):
        self.features = torch.zeros(self.size, self.dim)
        self.labels = torch.full((self.size,), -1, dtype=torch.long)
        self._seen_ids: Dict[str, int] = {}

    def clear_if_hash_changed(self, new_hash: str) -> None:
        if new_hash and self.dataset_hash and new_hash != self.dataset_hash:
            self.reset(new_hash)
        elif new_hash and not self.dataset_hash:
            self.dataset_hash = new_hash

    def reset(self, dataset_hash: str = "") -> None:
        self.pointers = 0
        self.filled = 0
        self.features.zero_()
        self.labels.fill_(-1)
        self.sample_ids = []
        self._seen_ids.clear()
        self.dataset_hash = dataset_hash

    def enqueue(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        sample_ids: Optional[list] = None,
        split_name: str = "TRAIN",
    ) -> None:
        if split_name.upper() != self.split_allowed:
            raise ValueError("queue rejects non-TRAIN embeddings (got %s)" % split_name)
        features = features.detach().float().cpu()
        labels = labels.detach().long().cpu()
        n = features.shape[0]
        for i in range(n):
            sid = sample_ids[i] if sample_ids else str(self.pointers)
            if sid in self._seen_ids:
                continue
            idx = self.pointers % self.size
            self.features[idx] = features[i]
            self.labels[idx] = labels[i]
            self.pointers += 1
            self.filled = min(self.filled + 1, self.size)
            self._seen_ids[sid] = idx

    def get(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.filled == 0:
            empty = torch.zeros(0, self.dim, device=device)
            return empty, torch.zeros(0, dtype=torch.long, device=device)
        n = self.filled
        return self.features[:n].to(device), self.labels[:n].to(device)

    def state_dict(self) -> dict:
        return {
            "size": self.size,
            "dim": self.dim,
            "dataset_hash": self.dataset_hash,
            "pointers": self.pointers,
            "filled": self.filled,
            "features": self.features,
            "labels": self.labels,
            "seen_ids": dict(self._seen_ids),
        }

    def load_state_dict(self, state: dict) -> None:
        self.size = state["size"]
        self.dim = state["dim"]
        self.dataset_hash = state.get("dataset_hash", "")
        self.pointers = state["pointers"]
        self.filled = state["filled"]
        self.features = state["features"]
        self.labels = state["labels"]
        self._seen_ids = dict(state.get("seen_ids", {}))