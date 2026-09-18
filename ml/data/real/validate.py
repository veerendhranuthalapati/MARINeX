"""
Real-data pair validation with honest label semantics.

Real Sentinel-1 oil-spill label semantics (from the Zenodo record descriptions):
  * Part I  (oil class)   : mask foreground value 1 = oil-slick-like SAR pattern;
                            background = 0.
  * Part II (no-oil class): masks are ALL ZEROS by design (clean sea).
  * Part II (lookalike)   : masks are ALL ZEROS by design (non-oil dark SAR
                            signatures are encoded as negative foreground).
  * Part III              : locked test, never used for fitting/tuning.

So `has_oil`/`has_lookalike` CANNOT be inferred from mask values alone for the
no_oil/lookalike classes; the class label comes from the source archive. This
module checks each downloaded pair against these expectations and emits
valid_pairs.csv / invalid_pairs.csv (repeatably, never deleting data).
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from .manifest_build import ManifestRow

# Class -> accepted mask value semantics
CLASS_MASK_RULE: Dict[str, str] = {
    "oil": "positive_allowed",
    "no_oil": "zeros_only",
    "lookalike": "zeros_only",
}


@dataclass
class PairResult:
    sample_id: str
    valid: bool
    reason: str
    image_sha256: str
    mask_sha256: str
    image_dims: str
    mask_dims: str
    mask_unique: str
    positive_fraction: str
    class_: str

    def to_row(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "valid": "yes" if self.valid else "no",
            "reason": self.reason,
            "class": self.class_,
            "image_sha256": self.image_sha256,
            "mask_sha256": self.mask_sha256,
            "image_dims": self.image_dims,
            "mask_dims": self.mask_dims,
            "mask_unique_values": self.mask_unique,
            "positive_fraction": self.positive_fraction,
        }


def validate_downloaded(rows: List[ManifestRow]) -> List[PairResult]:
    """Validate only the rows whose image + mask were actually downloaded."""
    results: List[PairResult] = []
    for r in rows:
        if r.downloaded and r.mask_sha256 is not None:
            results.append(_check_pair(r))
    return results


def _check_pair(r: ManifestRow) -> PairResult:
    from . import verify
    iv = verify.profile_tiff(Path(r.image_abs_path))
    mv = verify.profile_mask(storage_abs(r))

    problems: List[str] = []
    if iv["width"] != mv["width"] or iv["height"] != mv["height"]:
        problems.append("dims_mismatch")
    if iv["has_nan"] or iv["has_inf"]:
        problems.append("image_nan_inf")
    rule = CLASS_MASK_RULE.get(r.klass)
    if rule == "zeros_only" and mv["positive_pixels"] > 0:
        problems.append("nonzero_mask_for_negative_class")
    if rule == "positive_allowed" and mv["positive_pixels"] == 0:
        problems.append("zero_mask_for_oil_class")

    return PairResult(
        sample_id=r.sample_id,
        valid=not problems,
        reason=";".join(problems) or "ok",
        image_sha256=r.image_sha256 or "",
        mask_sha256=r.mask_sha256 or "",
        image_dims="%dx%d" % (iv["width"], iv["height"]),
        mask_dims="%dx%d" % (mv["width"], mv["height"]),
        mask_unique=",".join(str(v) for v in mv["unique_values"]),
        positive_fraction=str(mv["positive_fraction"]),
        class_=r.klass,
    )


def storage_abs(r: ManifestRow) -> Path:
    from . import storage
    return storage.abspath(r.mask_rel_path)


def write_pair_csv(results: List[PairResult], out_dir: Path) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = [p for p in results if p.valid]
    invalid = [p for p in results if not p.valid]
    with open(out_dir / "valid_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(valid[0].to_row()) if valid else
                           ["sample_id", "valid", "reason", "class",
                            "image_sha256", "mask_sha256", "image_dims",
                            "mask_dims", "mask_unique_values", "positive_fraction"])
        w.writeheader()
        for p in valid:
            w.writerow(p.to_row())
    with open(out_dir / "invalid_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        cols = list(invalid[0].to_row()) if invalid else ["sample_id", "valid", "reason", "class"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for p in invalid:
            w.writerow({k: p.to_row().get(k, "") for k in cols})
    return {"valid": len(valid), "invalid": len(invalid)}