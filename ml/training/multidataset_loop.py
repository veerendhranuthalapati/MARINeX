"""One optimizer step over a homogeneous source batch. Does not launch a campaign."""

from __future__ import annotations

from typing import Dict, Iterable, List

import torch

from ml.data.multidataset.schema import UnifiedSample
from ml.data.multidataset.task_collator import collate_unified
from ml.models.multidataset.losses import TaskLossWeights, task_losses
from ml.models.multidataset.model import MultiTaskSARModel


def active_tasks_for_batch(batch: Dict[str, object]) -> List[str]:
    tasks = []
    if batch["has_segmentation"]:
        tasks.append("segmentation")
    if batch["has_scene"]:
        tasks.append("scene")
    if batch["has_mil"]:
        tasks.append("mil")
    if batch["has_detection"]:
        tasks.append("detection")
    return tasks


def train_step(
    model: MultiTaskSARModel,
    optimizer: torch.optim.Optimizer,
    samples: Iterable[UnifiedSample],
    weights: TaskLossWeights | None = None,
) -> Dict[str, object]:
    batch = collate_unified(list(samples))
    tasks = active_tasks_for_batch(batch)
    if not tasks:
        raise RuntimeError("batch has no supervision; refusing to train on unlabeled samples")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(
        batch["image"],
        batch["modality"],
        tasks,
        scene_ontology=batch["scene_ontology"],
    )
    loss, parts = task_losses(outputs, batch, weights=weights)
    loss.backward()
    optimizer.step()
    parts["dataset_id"] = batch["dataset_id"]
    parts["task"] = batch["task"]
    return parts
