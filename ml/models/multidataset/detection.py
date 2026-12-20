"""Box detection loss. A filled box is not a pixel-accurate oil mask."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterCellDetector(nn.Module):
    """One objectness logit and one box per feature cell. Cells are not pixels of the mask."""

    def __init__(self, channels: int):
        super().__init__()
        self.objectness = nn.Conv2d(channels, 1, kernel_size=1)
        self.box = nn.Conv2d(channels, 4, kernel_size=1)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.objectness(feat), self.box(feat)


def detection_targets(
    boxes_xyxy: List[torch.Tensor],
    input_hw: tuple,
    feat_hw: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each oil box to the feature cell that contains its center.

    Returns objectness target (N,1,h,w), box target (N,4,h,w), and a positive mask
    over cells. Negative cells mean "no annotated oil box center", not "clean sea".
    """
    height, width = input_hw
    fh, fw = feat_hw
    n = len(boxes_xyxy)
    obj = torch.zeros(n, 1, fh, fw, dtype=torch.float32)
    box_t = torch.zeros(n, 4, fh, fw, dtype=torch.float32)
    positive = torch.zeros(n, 1, fh, fw, dtype=torch.bool)
    for i, boxes in enumerate(boxes_xyxy):
        if boxes is None or boxes.numel() == 0:
            continue
        for box in boxes.detach().cpu():
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            if x1 <= x0 or y1 <= y0:
                continue
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            gx = min(fw - 1, max(0, int(cx / width * fw)))
            gy = min(fh - 1, max(0, int(cy / height * fh)))
            obj[i, 0, gy, gx] = 1.0
            positive[i, 0, gy, gx] = True
            box_t[i, :, gy, gx] = torch.tensor(
                [x0 / width, y0 / height, x1 / width, y1 / height], dtype=torch.float32
            )
    return obj, box_t, positive


def box_detection_loss(
    objectness_logits: torch.Tensor,
    box_pred: torch.Tensor,
    boxes_xyxy: List[torch.Tensor],
    input_hw: tuple,
) -> torch.Tensor:
    feat_hw = (int(objectness_logits.shape[-2]), int(objectness_logits.shape[-1]))
    obj_t, box_t, positive = detection_targets(boxes_xyxy, input_hw, feat_hw)
    obj_t = obj_t.to(objectness_logits.device)
    box_t = box_t.to(box_pred.device)
    positive = positive.to(box_pred.device)
    obj_loss = F.binary_cross_entropy_with_logits(objectness_logits, obj_t)
    if bool(positive.any()):
        pred = torch.sigmoid(box_pred)
        box_loss = F.smooth_l1_loss(pred[positive.expand_as(pred)], box_t[positive.expand_as(box_t)])
    else:
        box_loss = objectness_logits.sum() * 0.0
    return obj_loss + box_loss
