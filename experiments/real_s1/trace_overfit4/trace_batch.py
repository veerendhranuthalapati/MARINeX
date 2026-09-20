"""trace_batch.py — REAL_S1_V1 one actual batch through the real pipeline.

Read-only, no state written. Uses ONLY the exact modules/classes the trainer
imports (ml.data.real.dataset.*, ml.models.registry.build_model,
ml.evaluation.metrics.compute_pixel_metrics, BCEWithDiceLoss from the trainer).
"""
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\veere\Desktop\MARINeX")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.data.real.dataset import available_rows, RealS1Dataset, sar_collate_fn
from ml.evaluation.metrics import compute_pixel_metrics
from scripts.real_s1_train import build_model, BCEWithDiceLoss

CFG = {
    "manifest": ROOT / "data" / "manifests" / "REAL_S1_V1.csv",
    "tile": 256,
    "channels": ["VV", "VH"],
    "channels_idx": None,
}

rows = available_rows(CFG["manifest"], verify=False)
tiny_ids = {
    "R8346860_oil_00000", "R8346860_oil_00003", "R8346860_oil_00004",
    "R8346860_oil_00006", "R8346860_oil_00009", "R8346860_oil_00010",
    "R8346860_oil_00007", "R8346860_oil_00204", "R8346860_oil_00011",
    "R8346860_oil_00015", "R8346860_oil_00013", "R8346860_oil_00018",
    "R8346860_oil_00207", "R8346860_oil_00210", "R8346860_oil_00208",
    "R8346860_oil_00212",
}
tiny = [r for r in rows if Path(r.sample_id).stem in tiny_ids]
print(f"[trace] available_total={len(rows)}  tiny_selected={len(tiny)}")

ds = RealS1Dataset(
    rows=tiny, split_map={}, mode="train", tile=256,
    channels=list(CFG["channels"]), augment=False,
    crops_per_image=16, positive_fraction=0.5, seed=42,
    cache_max=64, cache_dir=None,
)
print(f"[trace] dataset_len={len(ds)}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
loader = iter(DataLoader(ds, batch_size=16, shuffle=True,
                         collate_fn=sar_collate_fn, num_workers=0))
img, mask, meta = next(loader)
print(f"[trace] img={tuple(img.shape)} mask={tuple(mask.shape)} "
      f"dtype={img.dtype}/{mask.dtype}")
print(f"[trace] img_norm_range=[{img.min().item():.4f},{img.max().item():.4f}] "
      f"mean={img.mean().item():.4f} std={img.std().item():.4f}")
pos_frac = (mask.sum().item() / mask.numel())
print(f"[trace] mask_positive_fraction={pos_frac:.6f} "
      f"(expected ~0.0565 for this tiny set)")

model = build_model("unet", in_channels=2, num_classes=1, base_features=32)
model.to(dev).eval()
with torch.no_grad():
    logits = model(img.to(dev))
probs = torch.sigmoid(logits)
pred = (probs > 0.5).float()
print(f"[trace] logits=({tuple(logits.shape)}) prob=[{probs.min().item():.4f},"
      f"{probs.max().item():.4f}] pred_pos_frac={(pred.sum().item()/pred.numel()):.6f}")

m = compute_pixel_metrics(
    y_true=mask.numpy().astype(np.uint8),
    y_pred=pred.cpu().numpy().astype(np.uint8),
    y_prob=probs.cpu().numpy(),
)
print(f"[trace] pixel_metrics dice={m['dice']:.6f} iou={m['iou']:.6f} "
      f"precision={m['precision']:.6f} recall={m['recall']:.6f} "
      f"fpr={m['false_positive_rate']:.6f}")

loss_fn = BCEWithDiceLoss(pos_weight=50.0).to(dev)
loss = loss_fn(logits, mask.to(dev))
print(f"[trace] BCEWithDiceLoss(pos_weight=50.0) = {loss.item():.6f}")
