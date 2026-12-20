import numpy as np
import pytest

from app.services.characterization.mask_analysis import characterize_binary_mask


def test_empty_mask():
    mask = np.zeros((64, 64), dtype=np.uint8)
    res = characterize_binary_mask(mask)
    assert res.connected_component_count == 0
    assert res.raw_pixel_area == 0
    assert "pixel_metrics_only" in " ".join(res.limitations)


def test_single_component_pixel_metrics():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[10:20, 8:22] = 1
    res = characterize_binary_mask(mask)
    assert res.connected_component_count == 1
    c = res.components[0]
    assert c.pixel_area == 140
    assert c.physical_area_m2 is None


def test_physical_area_with_spacing():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:8, 2:8] = 1
    res = characterize_binary_mask(mask, pixel_spacing_m=10.0)
    assert res.components[0].physical_area_m2 == 3600.0


def test_multiple_components():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:10, 5:10] = 1
    mask[25:30, 25:30] = 1
    res = characterize_binary_mask(mask, min_component_pixels=5)
    assert res.connected_component_count == 2