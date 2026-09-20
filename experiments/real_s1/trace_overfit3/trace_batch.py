"""trace_one_batch.py — REAL_S1_V1: one real training batch traced e2e.

Uses ONLY the exact modules the trainer imports (confirmed via
`Select-String` earlier in this session):
  from ml.data.real.dataset import available_rows, RealS1Dataset, sar_collate_fn
  from ml.evaluation.metrics import compute_pixel_metrics
  from ml.models.registry import build_model
Loads the tiny_overfit2 16-row subset from the REAL_S1_V1 manifest, builds the
exact training batch, runs the exact registry U-Net (untrained init), applies
the exact BCE+soft-Dice loss that `scripts/real_s1_train.py` instantiates
(pos_weight=50.0), and reports the real numbers. Read-only: no state written.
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
from ml.models.registry import build_model
from ml.losses.segmentation_losses import BCEWithDiceLoss

MANIFEST = ROOT / "data" / "manifests" / "REAL_S1_V1.csv"

# exact tiny_overfit2 subset (the 16 samples picked by scripts/real_s1_train.py
# tiny-mode pickers: oil positives only, tile 256)
TINY = {
    "R8346860_oil_00000", "R8346860_oil_00003", "R8346860_oil_00004",
    "R8346860_oil_00006", "R8346860_oil_00009", "R8346860_oil_00010",
    "R8346860_oil_00007", "R8346860_oil_00204", "R8346860_oil_00011",
    "R8346860_oil_00015", "R8346860_oil_00013", "R8346860_oil_00018",
    "R8346860_oil_00207", "R8346860_oil_00210", "R8346860_oil_00208",
    "R8346860_oil_00212",
}

rows = available_rows(MANIFEST)
tiny = [r for r in rows if Path(r.sample_id).stem in TINY]
print(f"[trace] available_rows={len(rows)}  tiny_overfit2_selected={len(tiny)}")

ds = RealS1Dataset(
    rows=tiny,
    mode="train",
    tile=256,
    channels=list(["VV", "VH"]),
    augment=False,
    normalize=True,          # clip(-50,10) as documented in ml/data/real/dataset.py
    crops_per_image=1,
    positive_fraction=0.5,
    seed=42,
    cache_dir=None,
)
print(f"[trace] dataset_len={len(ds)}")

loader = DataLoader(ds, batch_size=min(16, len(ds)), shuffle=False,
                    collate_fn=sar_collate_fn, num_workers=0)
img, mask, meta = next(iter(loader))
img = img.float(); mask = mask.float()
print(f"[trace] batch img={tuple(img.shape)} mask={tuple(mask.shape)}")
print(f"[trace] img_norm_range=[{img.min().item():.4f}, {img.max().item():.4f}] "
      f"img_mean={img.mean().item():.4f} img_std={img.std().item():.4f}")
pos_frac = (mask.sum().item() / mask.numel())
print(f"[trace] mask_positive_fraction={pos_frac:.6f}")

# untrained init forward (registry U-Net, base 32, deterministic init at seed)
model = build_model("unet", in_channels=2, num_classes=1, base_features=32)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(dev).eval()
with torch.no_grad():
    logits = model(img.to(dev))
probs = torch.sigmoid(logits).cpu()
pred = (probs > 0.5).float()
print(f"[trace] logits={tuple(logits.shape)} "
      f"prob_range=[{probs.min().item():.4f},{probs.max().item():.4f}] "
      f"pred_positive_fraction={(pred.sum().item()/pred.numel()):.5f}")

metrics = compute_pixel_metrics(mask.numpy().astype(np.uint8),
                                pred.numpy().astype(np.uint8),
                                probs.numpy())
print(f"[trace] compute_pixel_metrics: dice={metrics['dice']:.4f} "
      f"iou={metrics['iou']:.4f} precision={metrics['precision']:.4f} "
      f"recall={metrics['recall']:.4f} fpr={metrics['false_positive_rate']:.4f}")

loss_fn = BCEWithDiceLoss(pos_weight=50.0).to(dev)
loss = loss_fn(logits, mask.to(dev))
print(f"[trace] BCEWithDiceLoss(pos_weight=50.0) = {loss.item():.6f}")
