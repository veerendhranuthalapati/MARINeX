"""
MARINeX REAL-world data foundation (additive to the synthetic baseline).

Modules
-------
storage : env-driven MARINEX_DATA_ROOT layout (everything large lives outside git)
zenodo  : Zenodo record metadata + remote 7z subset extraction (REAL_S1_V1)
manifest_build : REAL_S1_V1 manifest / inventory builder
verify   : archive + extracted content verification (TIFF / mask)
validate : real label-semantics pair validation (valid_pairs / invalid_pairs)
scene    : conservative parent-scene grouping + group-aware split (Part III locked)
inspect  : dataset summary (json/csv) + sample visual panels

Rules honored here:
  * Nothing is fabricated: shas/stats are computed only for downloaded files;
    archives we do not download carry null checksums and status not_downloaded.
  * The test archive (Part III, 10.5281/zenodo.13761290) is LOCKED and only
    appears in the manifest as LOCKED_TEST; it is never used for fitting/tuning.
  * No random patch-level split: every split groups by parent_scene_id.
"""

from . import storage, zenodo  # noqa: F401

__all__ = ["storage", "zenodo"]