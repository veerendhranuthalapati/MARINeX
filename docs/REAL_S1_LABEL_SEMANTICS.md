# REAL_S1_V1 Label Semantics

The Zenodo collection encodes sample identity by which ARCHIVE a file came from.
Mask pixel values are only meaningful for the oil class.

| Class | Source | Mask content |
|---|---|---|
| `oil` | Part I (8346860) | foreground 1 = oil-slick-like SAR pattern; 0 = background |
| `no_oil` | Part II (8253899, no-oil set) | ALL ZEROS by design (clean sea) |
| `lookalike` | Part II (8253899, look-alike set) | ALL ZEROS by design (non-oil dark SAR signatures encoded as NEGATIVE foreground) |
| `oil / no_oil / lookalike` | Part III (13761290, LOCKED TEST) | as Part I / Part II per class folder |

## Implications (hard rules)
1. **Never infer class from mask value.** A zero mask means "no oil-like positive"
   — it does NOT tell you whether the sample is clean sea or a look-alike.
   `class` always comes from `manifest.class` (source archive member folder).
2. Same mask would look identical for a no-oil and a look-alike sample; the two
   classes are separated only by provenance (`sample_id` / archive member).
3. Validation therefore enforces:
   - `oil` samples: mask == 1 allowed; a zero oil mask is flagged.
   - `no_oil` / `lookalike`: a NONZERO mask is flagged
     (`nonzero_mask_for_negative_class`).
4. Object-level metrics (region counts, detection rate) are only meaningful for
   the `oil` class. Part III is locked and excluded from all fitting/tuning.

## Preprocessing guidance
- Build binary targets as `(mask == 1)`; never threshold zero-mask negatives.
- Normalization (percentile `(2,98)` per the synthetic convention) must be computed
  from TRAIN only; tile patches never cross splits.