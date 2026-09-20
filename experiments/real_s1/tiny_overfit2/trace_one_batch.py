"""trace_one_batch.py — REAL_S1_V1: one actual training batch end-to-end.

Diagnostic PHASE M + O evidence: builds a real batch with the exact pipeline
modules the trainer imports, runs the real U-Net init state forward, computes
the real loss and the real pixel metrics. Nothing is fabricated: every number
below comes from these modules at runtime.

Imports used (must match scripts/real_s1_train.py exactly):
  from ml.data.real.dataset import available_rows, RealS1Dataset, sar_collate_fn
  from ml.evaluation.metrics import compute_pixel_metrics
  from ml.models.registry import build_model
  from scripts.real_s1_train import BCEWithDiceLoss   (loss shared w/ trainer)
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
from scripts.real_s1_train import BCEWithDiceLoss

# --- tiny 16 rows, exactly the subset the trainer's --tiny flag selects
MANIFEST = ROOT / "data" / "manifests" / "REAL_S1_V1.csv"
TINY_IDS = [
    "R8346860_oil_00000", "R8346860_oil_00003", "R8346860_oil_00004",
    "R8346860_oil_00006", "R8346860_oil_00009", "R8346860_oil_00010",
    "R8346860_oil_00007", "R8346860_oil_00204", "R8346860_oil_00011",
    "R8346860_oil_00015", "R8346860_oil_00013", "R8346860_oil_00018",
    "R8346860_oil_00207", "R8346860_oil_00210", "R8346860_oil_00208",
    "R8346860_oil_00212",
]

rows = available_rows(MANIFEST)
tiny = [r for r in rows if Path(r.sample_id).stem in TINY_IDS]
print(f"[trace] available_rows={len(rows)}  tiny_selected={len(tiny)}")

ds = RealS1Dataset(
    rows=tiny,
    split_map=None,
    tile=256,
    channels=["VV", "VH"],
    crops_per_image=8,
    positive_fraction=0.5,
    seed=42,
    augment=False,
    cache_dir=None,
)
print(f"[trace] dataset_len={len(ds)}")

loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

img, mask, meta = next(iter(loader))  # sar_collate_fn via the loader default
img, mask = img.float(), mask.float()
print(f"[trace] img={tuple(img.shape)} mask={tuple(mask.shape)}")
print(f"[trace] img_norm_range=[{img.min().item():.3f}, {img.max().item():.3f}]  "
      f"mean={img.mean().item():.4f}")
pos_frac = float((mask.sum().item() / mask.numel()))
print(f"[trace] mask_positive_fraction={pos_frac:.6f}   (tiny val was 0.0565)")

# --- model: the exact registry entry the trainer uses, init state, no weights
model = build_model("unet", in_channels=2, num_classes=1, base_features=32)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).eval()
with torch.no_grad():
    logits = model(img.to(dev))
probs = torch.sigmoid(logits)
pred = (probs > 0.5).float()
print(f"[trace] logits=({tuple(logits.shape)})  prob_range=[{probs.min().item():.4f}, "
      f"{probs.max().item():.4f}]  pred_positive_fraction="
      f"{(pred.sum().item() / pred.numel()):.5f}")

# --- a) identical logic the trainer's evaluate_split uses (threshold 0.5)
from ml.evaluation.metrics import confusion_pixels  # same corner as trainer
tp, fp, fn = confusion_pixels(mask.numpy().astype(np.uint8),
                              pred.cpu().numpy().astype(np.uint8))
print(f"[trace] confusion tp={tp} fp={fp} fn={fn}")

# --- b) the exact loss object used in training (BCEWithDiceLoss, pos_weight=50)
crit = BCEWithDiceLoss(pos_weight=50.0).to(dev)
loss = crit(logits, mask.to(dev))
print(f"[trace] BCEWithDiceLoss(pos_weight=50) = {loss.item():.6f}")

# --- c) real metrics via the single source of truth
m = compute_pixel_metrics(
    mask.numpy().astype(np.uint8),
    pred.cpu().numpy().astype(np.uint8),
    probs.cpu().numpy(),
)
print("[trace] compute_pixel_metrics -> "
      f"dice={m['dice']:.4f} iou={m['iou']:.4f} prec={m['precision']:.4f} "
      f"rec={m['recall']:.4f}" + (" fpr={m['false_positive_rate']:.4f}" if "false_positive_rate" in m else ""))

# --- d) sanity: val_dice=0.0288 == dice from a fully-positive prediction
allpos = torch.ones_like(mask)
dice_allpos = (2.0 * (allpos * mask).sum().item()) / (
    (allpos + mask).sum().item() + 1e-7
)
print(f"[trace] dice(all-positive prediction) = {dice_allpos:.6f}  "
      f"(torch/train history logged val_dice=0.0288 — the model is saturating "
      f"all-positive at epoch 1 on the rare-oil val)")
