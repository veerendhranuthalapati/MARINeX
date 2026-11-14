"""V3.2 stratified sampler invariants (train tile index only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.data.external.cantarell_slick_components import audit_train_split
from ml.data.external.cantarell_tiles import (
    V32_MIX_KEYS,
    analyze_weighted_distribution,
    build_train_tile_index,
    compute_sampler_weights_v32,
    compute_sampler_weights_v33,
)
from ml.evaluation.external.cantarell2020 import default_dataset_root, load_split


@pytest.fixture(scope="module")
def v32_weights():
    root = default_dataset_root()
    if not root.is_dir():
        pytest.skip("Cantarell dataset not present")
    thr = audit_train_split(root)["thresholds_train_only"]
    train = load_split(root, "train")
    records = build_train_tile_index(train)
    sid = {s.sample_id: s for s in train}
    w, meta = compute_sampler_weights_v32(records, sid, thr)
    return w, meta, thr


def test_v32_mix_sums_to_one(v32_weights):
    w, meta, _ = v32_weights
    assert len(w) == len(meta) == 1296
    assert np.isclose(w.sum(), 1.0)
    cats = {m["sampling_category"] for m in meta}
    assert cats <= set(V32_MIX_KEYS)


def test_v33_expected_stratum_mass(v32_weights):
    root = default_dataset_root()
    if not root.is_dir():
        pytest.skip("Cantarell dataset not present")
    thr = audit_train_split(root)["thresholds_train_only"]
    train = load_split(root, "train")
    records = build_train_tile_index(train)
    sid = {s.sample_id: s for s in train}
    w, meta = compute_sampler_weights_v33(records, sid, thr)
    dist = analyze_weighted_distribution(w, meta, label="test")
    exp = dist["bucket_fraction_expected"]
    assert np.isclose(exp["natural"], 0.92, atol=1e-3)
    assert np.isclose(exp["small"], 0.05, atol=1e-3)
    assert np.isclose(exp["thin"], 0.02, atol=1e-3)
    assert np.isclose(exp["hard_negative"], 0.01, atol=1e-3)


def test_v32_expected_stratum_mass(v32_weights):
    w, meta, _ = v32_weights
    dist = analyze_weighted_distribution(w, meta, label="test")
    exp = dist["bucket_fraction_expected"]
    assert np.isclose(exp["natural"], 0.70, atol=1e-3)
    assert np.isclose(exp["small"], 0.15, atol=1e-3)
    assert np.isclose(exp["thin"], 0.10, atol=1e-3)
    assert np.isclose(exp["hard_negative"], 0.05, atol=1e-3)
