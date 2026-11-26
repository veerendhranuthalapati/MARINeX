"""REAL_S1_V2 staging layout (additive)."""

from pathlib import Path

from ml.data.v2.registry import RegistryRow, write_registry_csv
from ml.data.v2.staging import ensure_v2_staging_layout, v2_staging_root


def test_v2_staging_layout_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MARINEX_DATA_ROOT", str(tmp_path))
    root = ensure_v2_staging_layout()
    assert root == tmp_path / "staging" / "real_s1_v2"
    assert (root / "asf" / "catalog").is_dir()
    assert v2_staging_root().name == "real_s1_v2"


def test_registry_csv_roundtrip(tmp_path):
    p = tmp_path / "registry" / "samples.csv"
    n = write_registry_csv(
        p,
        [
            RegistryRow(
                dataset_name="TEST",
                source_url="",
                doi="",
                licence="",
                original_file="",
                scene_id="scene1",
                patch_id="",
                acquisition_time="",
                geographic_location="",
                sensor="Sentinel-1",
                polarisation="VV+VH",
                input_units="",
                spatial_resolution_m="",
                image_dimensions="",
                ground_truth_type="UNLABELED",
                annotation_provenance="",
                annotation_confidence="",
                original_split="",
                internal_split="STAGING_HOLD",
                sha256="",
                notes="",
            )
        ],
    )
    assert n == 1
    text = p.read_text(encoding="utf-8")
    assert "scene1" in text
