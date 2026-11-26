# Label harmonisation (V2)

See `ml/data/v2/label_schema.py` for machine-readable semantics.

## Principles

1. **Segmentation** uses unified values `{0, 1}` only when source annotation semantics support the mapping.
2. **Image-level negatives** (GlobalOSD look-alike) ≠ pixel-level look-alike masks unless the archive provides them.
3. **REAL_S1_V1** `no_oil` / `lookalike` all-zero masks are intentional class carriers — do not relabel.
4. **PALSAR HH** (SOS) stays out of the primary Sentinel-1 VV/VH U-Net until a separate adapter exists.

## Patch-level classification (optional future)

Maintain a parallel manifest for oil vs look-alike vs clean **patches** when only image-level labels exist.
