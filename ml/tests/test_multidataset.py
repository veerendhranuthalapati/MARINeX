"""Unit tests for the unified multi-dataset adapters. No full training run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from ml.data.multidataset.balanced_sampler import SourceTaskBatchSampler
from ml.data.multidataset.candidates import (
    candidate_supervision,
    extract_candidates,
    fit_candidate_classifiers,
)
from ml.data.multidataset.csiro_dataset import CsiroChipDataset, CsiroDatasetMissing
from ml.data.multidataset.duplicates import dhash_uint8, exact_duplicate_groups, hamming
from ml.data.multidataset.eval_protocol import precision_at_recall, summarize_scenes
from ml.data.multidataset.modality_adapters import (
    MODALITY_GRAYSCALE,
    MODALITY_VV,
    MODALITY_VV_VH,
    ModalityError,
    ModalityStem,
    validate_modality_tensor,
)
from ml.data.multidataset.ontologies import class_index, refuse_cross_ontology
from ml.data.multidataset.real_s1_dataset import RealS1UnifiedDataset
from ml.data.multidataset.schema import UnifiedSample
from ml.data.multidataset.split_validation import SplitLeakageError, assert_groups_single_split
from ml.data.multidataset.synthetic_dataset import SyntheticUnifiedDataset
from ml.data.multidataset.sos_dataset import SosUnifiedDataset
from ml.data.sos.sentinel_vv import SosPair
from ml.data.multidataset.task_collator import collate_unified
from ml.evaluation.real_s1_val import scene_record
from ml.models.multidataset.checkpoint import load_checkpoint, save_checkpoint
from ml.models.multidataset.losses import task_losses
from ml.models.multidataset.mil import SpatialAttentionMIL, topk_pool
from ml.models.multidataset.model import MultiTaskSARModel
from ml.training.multidataset_loop import train_step

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "manifests" / "REAL_S1_V2.csv"
B0_CONFIG = ROOT / "configs" / "training" / "research" / "b0_real_s1_unet_frozen.yaml"


def _sample(**kwargs) -> UnifiedSample:
    base = dict(
        dataset_id="FIXTURE",
        sample_id="s0",
        source_id="src",
        group_id="g0",
        modality=MODALITY_VV_VH,
        image=torch.zeros(2, 16, 16),
        original_hw=(16, 16),
        normalization="fixture",
        task="segmentation",
        annotation_provenance="unit",
    )
    base.update(kwargs)
    return UnifiedSample(**base)


def _model():
    return MultiTaskSARModel(
        {MODALITY_VV_VH: 2, MODALITY_VV: 1, MODALITY_GRAYSCALE: 1},
        width=8,
        scene_ontologies={"real_s1_scene": 3, "csiro_binary": 2, "dartis_scene": 2},
        enable_contrastive=True,
    )


def test_registry_file_declares_every_requested_source():
    path = ROOT / "configs" / "datasets" / "dataset_registry.yaml"
    if not path.is_file():
        pytest.skip("registry is written by scripts/multidataset_inventory.py")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = {row["dataset_id"] for row in data["datasets"]}
    for required in (
        "REAL_S1_V2",
        "SYNTHETIC_MARINEX",
        "DARTIS_2019",
        "CSIRO_S1_OIL_NO_OIL",
        "SOS_SENTINEL_VV",
        "CANTARELL_2020",
        "CANTARELL_V3",
        "CANTARELL_V3_3",
    ):
        assert required in ids


def test_frozen_v2_manifest_hash_matches_b0_contract():
    import hashlib
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    config = yaml.safe_load(B0_CONFIG.read_text(encoding="utf-8"))
    assert digest == config["dataset"]["manifest_sha256"]


def test_locked_test_loader_is_refused():
    with pytest.raises(PermissionError):
        RealS1UnifiedDataset(
            [{"sample_id": "x", "class": "oil", "v2_split": "LOCKED_TEST", "source_record": "13761290"}],
            cache_dir=Path("."),
        )


def test_modality_refuses_fake_second_channel():
    gray = torch.zeros(1, 8, 8)
    validate_modality_tensor(gray, MODALITY_GRAYSCALE)
    validate_modality_tensor(gray, MODALITY_VV)
    with pytest.raises(ModalityError):
        validate_modality_tensor(torch.zeros(2, 8, 8), MODALITY_GRAYSCALE)
    stem = ModalityStem(MODALITY_GRAYSCALE, 4)
    assert stem(gray.unsqueeze(0)).shape[1] == 4


def test_ontologies_do_not_share_indices():
    assert class_index("csiro_binary", "oil") == 1
    assert class_index("real_s1_scene", "oil") == 0
    with pytest.raises(ValueError):
        refuse_cross_ontology("csiro_binary", "real_s1_scene")
    with pytest.raises(KeyError):
        class_index("csiro_binary", "lookalike")
    with pytest.raises(KeyError):
        class_index("dartis_scene", "no_oil")


def test_collate_keeps_missing_mask_missing():
    a = _sample(
        modality=MODALITY_GRAYSCALE,
        image=torch.zeros(1, 8, 8),
        task="mil",
        pixel_mask=None,
        scene_label="oil",
        scene_ontology="csiro_binary",
        bag_label=1,
        sample_id="a",
    )
    b = _sample(
        modality=MODALITY_GRAYSCALE,
        image=torch.ones(1, 8, 8),
        task="mil",
        pixel_mask=None,
        scene_label="no_oil_including_lookalikes",
        scene_ontology="csiro_binary",
        bag_label=0,
        sample_id="b",
    )
    batch = collate_unified([a, b])
    assert batch["pixel_mask"] is None
    assert batch["has_segmentation"] is False
    assert batch["bag_label"].tolist() == [1, 0]


def test_csiro_batch_does_not_train_segmentation_head():
    model = _model()
    samples = [
        _sample(
            dataset_id="CSIRO_S1_OIL_NO_OIL",
            modality=MODALITY_GRAYSCALE,
            image=torch.rand(1, 32, 32),
            task="mil",
            pixel_mask=None,
            scene_label="oil" if i == 0 else "no_oil_including_lookalikes",
            scene_ontology="csiro_binary",
            bag_label=1 if i == 0 else 0,
            sample_id="c%d" % i,
            original_hw=(32, 32),
        )
        for i in range(2)
    ]
    batch = collate_unified(samples)
    outputs = model(batch["image"], batch["modality"], ["mil", "scene"], batch["scene_ontology"])
    assert outputs.segmentation_logits is None
    loss, parts = task_losses(outputs, batch)
    assert parts["segmentation"] == 0.0
    loss.backward()
    assert model.seg_head.weight.grad is None


def test_detection_batch_does_not_use_a_pixel_mask():
    model = _model()
    box = torch.tensor([[8.0, 8.0, 24.0, 24.0]])
    samples = [
        _sample(
            dataset_id="DARTIS_2019",
            modality=MODALITY_GRAYSCALE,
            image=torch.rand(1, 32, 32),
            task="detection",
            pixel_mask=None,
            scene_label="annotated_oil",
            scene_ontology="dartis_scene",
            bag_label=1,
            boxes_xyxy=box.clone(),
            sample_id="d%d" % i,
            original_hw=(32, 32),
        )
        for i in range(2)
    ]
    batch = collate_unified(samples)
    assert batch["pixel_mask"] is None
    outputs = model(batch["image"], batch["modality"], ["detection", "mil", "scene"], "dartis_scene")
    loss, parts = task_losses(outputs, batch)
    assert parts["segmentation"] == 0.0
    assert parts["detection"] > 0.0
    loss.backward()


def test_source_balanced_sampler_is_pure_and_respects_groups():
    dataset_ids = ["A"] * 4 + ["B"] * 4
    tasks = ["segmentation"] * 8
    groups = ["g0", "g0", "g1", "g2", "h0", "h1", "h2", "h3"]
    sampler = SourceTaskBatchSampler(
        dataset_ids,
        tasks,
        {("A", "segmentation"): 1.0, ("B", "segmentation"): 1.0},
        batch_size=2,
        num_batches=6,
        seed=42,
        group_ids=groups,
    )
    seen = []
    for batch in sampler:
        ids = [dataset_ids[i] for i in batch]
        assert len(set(ids)) == 1
        gids = [groups[i] for i in batch]
        assert len(gids) == len(set(gids))
        seen.append(ids[0])
    assert "A" in seen and "B" in seen


def test_split_group_leakage_is_an_error():
    with pytest.raises(SplitLeakageError):
        assert_groups_single_split(["scene", "scene"], ["TRAIN", "VAL"])
    owner = assert_groups_single_split(["s1", "s1"], ["TRAIN", "TRAIN"])
    assert owner["s1"] == "TRAIN"
    with pytest.raises(SplitLeakageError):
        assert_groups_single_split([""], ["TRAIN"])


def test_exact_and_perceptual_duplicates():
    groups = exact_duplicate_groups(["a", "b", "c"], ["h1", "h1", "h2"])
    assert groups[0]["n"] == 2
    gray = np.zeros((32, 32), np.uint8)
    gray[4:20, 4:20] = 200
    digest = dhash_uint8(gray)
    assert hamming(digest, dhash_uint8(gray.copy())) == 0


def test_mil_attention_sums_to_one_and_topk_is_stable():
    head = SpatialAttentionMIL(4)
    feat = torch.randn(2, 4, 8, 8)
    logit, weights = head(feat)
    assert logit.shape == (2, 1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-5)
    pooled = topk_pool(weights, k=3)
    assert torch.allclose(pooled.sum(dim=1), torch.ones(2), atol=1e-5)
    logit.sum().backward()


def test_checkpoint_roundtrip(tmp_path: Path):
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # One step so optimizer state exists.
    sample = _sample(
        image=torch.rand(2, 32, 32),
        pixel_mask=torch.zeros(1, 32, 32),
        original_hw=(32, 32),
        scene_label=None,
    )
    sample.pixel_mask[:, 4:12, 4:12] = 1
    train_step(model, opt, [sample, sample])
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, opt, {"step": 1, "experiment_id": "unit"})
    restored = _model()
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    payload = load_checkpoint(path, restored, restored_opt)
    assert payload["step"] == 1
    for a, b in zip(model.parameters(), restored.parameters()):
        assert torch.equal(a, b)


def test_candidate_features_and_ambiguous_exclusion():
    image = np.zeros((1, 16, 16), np.float32)
    prob = np.zeros((16, 16), np.float32)
    image[0, 2:6, 2:6] = 0.8
    prob[2:6, 2:6] = 0.9
    rows = extract_candidates(image, prob, threshold=0.5)
    assert len(rows) == 1
    assert rows[0]["area"] == 16
    assert np.isnan(rows[0]["vh_mean"])
    assert candidate_supervision(0.8, "oil") == "positive"
    assert candidate_supervision(0.1, "oil") == "exclude"
    assert candidate_supervision(0.0, "lookalike") == "negative"
    assert candidate_supervision(0.0, "no_oil") == "negative"
    x = np.array([[0.0], [0.0], [1.0], [1.0]], np.float32)
    y = np.array([0, 0, 1, 1])
    fitted = fit_candidate_classifiers(x, y)
    assert set(fitted) == {"logistic_regression", "random_forest", "gradient_boosting"}


def test_validation_aggregation_uses_existing_protocol():
    records = []
    for i, klass in enumerate(["oil", "no_oil", "lookalike"] * 2):
        gt = np.zeros((32, 32), np.uint8)
        prob = np.full((32, 32), 0.05, np.float32)
        if klass == "oil":
            gt[8:16, 8:16] = 1
            prob[8:16, 8:16] = 0.95
        records.append(scene_record("s%d" % i, klass, prob, gt))
    summary = summarize_scenes(records, n_boot=10, seed=0)
    assert summary["ap_grid_global"] is not None
    assert summary["n_scenes"] == 6
    assert precision_at_recall(summary, 0.50) is not None


def test_masked_pixels_are_not_negative_targets():
    model = _model()
    image = torch.zeros(2, 32, 32)
    target = torch.zeros(1, 32, 32)
    valid = torch.zeros(1, 32, 32)
    valid[:, :16] = 1
    target[:, 4:10, 4:10] = 1
    image[:, 4:10, 4:10] = 1
    sample = _sample(image=image, pixel_mask=target, pixel_valid=valid, original_hw=(32, 32), scene_label=None)
    batch = collate_unified([sample, sample])
    outputs = model(batch["image"], MODALITY_VV_VH, ["segmentation"])
    loss, _ = task_losses(outputs, batch)
    # Flipping invalid pixels must not change the masked loss.
    target2 = target.clone()
    target2[:, 16:] = 1
    sample2 = _sample(image=image, pixel_mask=target2, pixel_valid=valid, original_hw=(32, 32), scene_label=None, sample_id="z")
    batch2 = collate_unified([sample2, sample2])
    outputs2 = model(batch2["image"], MODALITY_VV_VH, ["segmentation"])
    loss2, _ = task_losses(outputs2, batch2)
    assert torch.allclose(loss, loss2)


def test_tiny_overfit_learns_a_square():
    torch.manual_seed(42)
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    image = torch.zeros(2, 32, 32)
    mask = torch.zeros(1, 32, 32)
    image[:, 8:24, 8:24] = 1
    mask[:, 8:24, 8:24] = 1
    samples = [
        _sample(image=image.clone(), pixel_mask=mask.clone(), original_hw=(32, 32), scene_label=None, sample_id="p%d" % i)
        for i in range(2)
    ]
    first = None
    last = None
    for _ in range(40):
        parts = train_step(model, opt, samples)
        last = parts["segmentation"]
        if first is None:
            first = last
    assert last < first * 0.5
    model.eval()
    with torch.no_grad():
        out = model(image.unsqueeze(0), MODALITY_VV_VH, ["segmentation"])
        prob = torch.sigmoid(out.segmentation_logits)[0, 0]
    assert float(prob[8:24, 8:24].mean()) > 0.7
    assert float(prob[:4, :4].mean()) < 0.4


def test_synthetic_loader_uses_oil_value_only(tmp_path: Path):
    root = tmp_path / "syn"
    for sub in ("images", "masks", "metadata"):
        (root / sub).mkdir(parents=True)
    image = np.zeros((8, 8, 3), np.uint8)
    image[:, :, 0] = 10
    image[:, :, 1] = 20
    mask = np.zeros((8, 8), np.uint8)
    mask[1:3, 1:3] = 1
    mask[5:7, 5:7] = 2
    Image.fromarray(image).save(root / "images" / "patch_a.png")
    Image.fromarray(mask).save(root / "masks" / "patch_a.png")
    (root / "metadata" / "patch_a.json").write_text('{"parent_scene_id": "SCENE_A"}', encoding="utf-8")
    ds = SyntheticUnifiedDataset(root, split="train", allowed_ids={"patch_a"})
    sample = ds[0]
    assert sample.image.shape[0] == 2
    assert int(sample.pixel_mask.sum()) == 4
    assert sample.group_id == "SCENE_A"
    assert sample.pixel_mask[0, 5, 5] == 0


def test_sos_loader_does_not_invent_vh(tmp_path: Path):
    image = np.zeros((16, 16, 3), np.uint8)
    image[:] = 40
    mask = np.zeros((16, 16), np.uint8)
    mask[2:5, 2:5] = 255
    image_path = tmp_path / "sentinel_1.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    ds = SosUnifiedDataset("train", pairs=[SosPair("1", "train", image_path, mask_path)])
    sample = ds[0]
    assert sample.image.shape[0] == 1
    assert sample.modality == MODALITY_VV
    assert float(sample.pixel_mask.sum()) == 9


def test_csiro_missing_root_is_reported(tmp_path: Path):
    with pytest.raises(CsiroDatasetMissing):
        CsiroChipDataset(tmp_path / "does_not_exist")


def test_csiro_loader_keeps_one_channel_and_bag_label(tmp_path: Path):
    for label, name in ((0, "class_0"), (1, "class_1")):
        folder = tmp_path / name
        folder.mkdir()
        arr = np.full((12, 12), 30 + label, np.uint8)
        Image.fromarray(arr).save(folder / ("chip_%d.jpg" % label))
    ds = CsiroChipDataset(tmp_path)
    assert len(ds) == 2
    sample = ds[1]
    assert sample.pixel_mask is None
    assert sample.image.shape[0] == 1
    assert sample.group_id is None
    assert sample.bag_label in (0, 1)
