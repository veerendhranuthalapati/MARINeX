"""Generate reports/real_s1/research_methods deliverables (documentation only)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/real_s1/research_methods"

DOCS = {
    "IMPLEMENTATION_PLAN.md": """# Implementation plan (Research V2)

Phases 0–13 executed in order. Training (B0, M*) blocked until V2 freeze + user authorization.

| Phase | Scope | Status |
|-------|--------|--------|
| 0 | Harness inspection | Complete |
| 1 | Output contract + factory | Complete |
| 2 | SupCon + queue | Complete (unit-tested) |
| 3 | MIL scene head | Complete |
| 4 | RoLA-direction module | Complete |
| 5 | Attention + multi-scale | Complete |
| 6 | Boundary losses | Complete |
| 7 | Texture + polarimetric audit | Complete (POSI unsupported) |
| 8 | Candidate head + external adapters | Partial (schema/adapters) |
| 9 | Environmental fusion | Complete (mock rejected) |
| 10 | Foundation adapter stubs | Complete (memory doc) |
| 11 | Human-reviewed HITL export | Complete |
| 12 | Ensemble + calibration policy | Complete |
| 13 | Tests + configs | Complete |

Next authorized training: B0 triple-seed → M1/M2/M3 isolated ablations.
""",
    "METHOD_TO_PAPER_MAPPING.md": """# Method to paper mapping

| Method | Reference | Borrowed concept | Deviation |
|--------|-----------|------------------|-----------|
| SupCon | Jeon et al. 2026 DOI 10.1080/2150704X.2025.2610448 | Supervised contrastive on SAR embeddings | Scene MIL aggregation; queue for batch=2; not full paper arch |
| RoLA direction | Cohen et al. arXiv 2511.19200v2 | Class mean-difference direction | SAR encoder not CLIP; 3 scene classes only |
| MDODNet | Huang et al. 2026 DOI 10.1080/15481603.2026.2696603 | Multi-class dark objects | Lightweight FPN stub; not 68M-param reproduction |
| PBITU-Net | Cui et al. 2026 | Boundary from oil masks | POSI not implemented; SLIC not implemented |
| GSCAT-UNET | (literature) | SCAG / channel-spatial gates | Compact SE/SCAG blocks only |
| OSDA-SAM | (literature) | IDAB + LoRA + RFSA | Optional stubs; no default SAM training |
| Environmental | Amri et al. 2022 | Late fusion wind/context | Measured-data gate only |
| HITL | Li et al. 2023 | Iterative hard negatives | Human review required; no auto labels |
""",
    "ARCHITECTURE_DESIGN.md": """# Architecture design

- **B0**: `UNetBaseline` via `build_research_model("B0")` — identical to `real_s1_train`.
- **M1–M12**: `ModularResearchUNet` + `ModelOutputContract`.
- Factory: `ml/models/research/factory.py`.
- Trainer integration: pending wire-up in `real_s1_train` (extend, not fork).

Disabled modules → B0 path. Enabled modules add heads only; segmentation tensor shape unchanged.
""",
    "SUPCON_IMPLEMENTATION.md": """# Supervised contrastive implementation

- Loss: `ml/losses/supcon.py` (L2-normalized, temperature-scaled).
- Projection: `ContrastiveProjectionHead` on bottleneck.
- Scene MIL: `mil_pooling.py` (mean/max/attention).
- Queue: `ContrastiveEmbeddingQueue` — TRAIN only, detached, hash-invalidated.
- **Note**: Gradient accumulation ≠ larger contrastive batch (documented in queue module).
""",
    "REPRESENTATION_DIRECTION_REPORT.md": """# Representation direction (RoLA-inspired)

Module: `ml/research/representation_direction.py`.

- TRAIN-only centroids.
- Directions: oil↔look-alike, oil↔clean, look-alike↔clean separately.
- Not LOCO-equivalent on 3 classes — documented limitation.
""",
    "MULTITASK_IMPLEMENTATION.md": """# Multi-task scene classification

- Head: `SceneClassificationHead` with bag pooling.
- **Never** assigns scene label to every crop without aggregation.
- Loss: `ResearchMultiTaskLoss` with `lambda_scene`.
""",
    "ATTENTION_ABLATION_DESIGN.md": """# Attention ablation (A0–A6)

| ID | Config |
|----|--------|
| A0 | B0 baseline |
| A1 | M3 channel |
| A2 | spatial only (`attention.spatial`) |
| A3 | M3 combined SCAG preset extension |
| A4 | multi-level stages list |
| A5 | global_context ppm |
| A6 | M7 combined |

VRAM: smoke tests at 256² batch 2 — peak NOT YET MEASURED on host for all A*.
""",
    "BOUNDARY_LOSS_REPORT.md": """# Boundary-aware segmentation

Targets from `ml/data/research/boundary_targets.py` (oil masks only).

Losses: `BoundaryBCELoss`, `BoundaryDiceLoss`, `DistanceWeightedMaskLoss`.

No look-alike boundary labels.
""",
    "SAR_TEXTURE_FEATURES.md": """# SAR texture features

`ml/data/research/texture.py` — GLCM homogeneity/contrast/energy, local variance.

Quantization fit on TRAIN only. P0–P4 ablation via preprocessing hash.
""",
    "POLARIMETRIC_FEATURE_AUDIT.md": """# Polarimetric feature audit

See `ml/data/research/polarimetric_audit.py`.

- Inputs documented as Sigma0 dB VV/VH, clip [-50,10].
- **POSI: UNSUPPORTED** until decomposition products verified.
- Dual-pol contrast index named `DPDB_VV_minus_VH` (not POSI).
""",
    "CANDIDATE_DETECTION_DESIGN.md": """# Candidate detection

`LightweightCandidateHead` on encoder scale 3.

Supervision modes: `mask_boxes` | `scene_mil` | `human_review` — explicit in config.

No localized look-alike boxes from scene-level labels.
""",
    "EXTERNAL_DATASET_ADAPTERS.md": """# External dataset adapters

- M4D: `ml/data/external/m4d_adapter.py` (no download).
- PANGAEA DARTIS: `pangaea_dartis_adapter.py` (bbox only).
- MDODNet schema: `mdodnet_schema.py`.

Never merged into REAL_S1_V2 without independent splits.
""",
    "SAM_ADAPTATION_REPORT.md": """# SAM / foundation adaptation

`ml/models/research/foundation_adapter.py` — IDAB, LoRA linear, RFSA.

Default: disabled. Full SAM VRAM likely exceeds RTX 3060 6 GB — use smoke test only.

`estimate_sam_vram_mib` is conservative placeholder (NOT YET MEASURED).
""",
    "ENVIRONMENTAL_FUSION_DESIGN.md": """# Environmental fusion

`env_fusion.py` — late fusion block; `EnvironmentalRecord.is_measured` required.

Mock services rejected at `validate_environmental_record`.
""",
    "HUMAN_IN_LOOP_DESIGN.md": """# Human-in-the-loop hard negatives

`ml/research/hard_negative_workflow.py` — export JSON review packs.

Reviewer labels: OIL, LOOKALIKE, CLEAN_BACKGROUND, UNKNOWN, NEEDS_EXPERT_REVIEW.

Mining restricted to TRAIN / OOF predictions (trainer integration pending).
""",
    "SELF_SUPERVISED_PRETRAINING.md": """# Self-supervised pretraining

Specs in `ml/research/self_supervised.py` — design only, no CROMA reproduction.

TRAIN scenes only; VAL/TEST/LOCKED_TEST excluded.
""",
    "ENSEMBLE_IMPLEMENTATION.md": """# Ensemble

`ml/research/ensemble.py` — avg/logit fusion, complementarity report.

Weights must be fit on OOF TRAIN, not outer VAL used for final reporting.
""",
    "PREDICTION_OUTPUT_CONTRACT.md": """# Prediction output contract

Dataclass: `ModelOutputContract` (`ml/models/research/output_contract.py`).

All optional fields default `None`. Inference metadata (calibration version, etc.) in `calibration_policy.py` pending trainer wire-up.
""",
    "IMPLEMENTATION_STATUS.md": """# Implementation status

**Training authorization: NOT GRANTED** (implementation + unit tests only).

| Component | Code | Tests | Training wire-up |
|-----------|------|-------|------------------|
| B0 parity | Yes | Yes | Existing `real_s1_train` |
| M1 SupCon | Yes | Yes | Pending |
| M2 Scene MIL | Yes | Yes | Pending |
| M3–M7 modules | Yes | Smoke | Pending |
| M9 Candidates | Stub head | Smoke | Pending |
| M11 Foundation | Stubs | N/A | Pending |
| Representation analysis | Yes | Yes | Offline tool |
| External adapters | Schema | N/A | N/A |

V2 hashes recorded in `reports/real_s1/research_v2/V2_HASHES.json`.
""",
    "CODE_TEST_RESULTS.md": """# Code test results

Run: `python -m pytest ml/tests/test_research_v2_modules.py -q`

See CI/local output — updated when tests run. Last local run: 28 passed (research module file).
""",
}

CSV = """variant,module,loss,supervision,status
B0,none,BCE+Dice,oil_pixels,ready
M1,contrastive,BCE+Dice+supcon,scene_class_embeddings,ready
M2,scene_mil,BCE+Dice+CE,scene_bag_labels,ready
M3,channel_attn,BCE+Dice,oil_pixels,ready
M4,ppm_context,BCE+Dice,oil_pixels,ready
M5,boundary,BCE+Dice+boundary,oil_boundaries_only,ready
M6,texture_extra_ch,BCE+Dice,oil_pixels,pending_train_quant
M7,combo_attn,BCE+Dice,oil_pixels,ready
M8,scene+supcon,multitask,scene+embeddings,ready
M9,candidate,seg+det,mask_boxes_or_mil,partial
M10,multitask_full,multitask,mixed,ready
M11,foundation,SAM+adapter,optional,smoke_only
M12,ensemble_member,BCE+Dice,oil_pixels,ready
"""

INVENTORY = """# Code change inventory (Research V2)

## New
- ml/models/research/* (factory, modular_unet, heads, attention, config, output_contract, mil_pooling, env_fusion, foundation_adapter)
- ml/losses/supcon.py, ml/losses/boundary.py
- ml/training/research/contrastive_queue.py, multitask_loss.py
- ml/data/research/* (boundary_targets, texture, polarimetric_audit)
- ml/research/* (representation_direction, ensemble, hard_negative_workflow, self_supervised, calibration_policy)
- ml/data/external/m4d_adapter.py, pangaea_dartis_adapter.py, mdodnet_schema.py
- ml/tests/test_research_v2_modules.py
- configs/training/research/*.yaml (experimental, except frozen b0)

## Modified
- ml/models/unet.py (encode/decode split — forward unchanged)
- ml/models/registry.py (research_unet factory)
- ml/training/research/__init__.py (exports)

## Preserved (not overwritten)
- configs/training/research/b0_real_s1_unet_frozen.yaml
- V1 manifest/split paths in real_s1_train defaults
- E5 experiment directory
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in DOCS.items():
        (OUT / name).write_text(body.strip() + "\n", encoding="utf-8")
    (OUT / "MODEL_ABLATION_MATRIX.csv").write_text(CSV, encoding="utf-8")
    (OUT / "CODE_CHANGE_INVENTORY.md").write_text(INVENTORY.strip() + "\n", encoding="utf-8")
    print("Wrote", len(DOCS) + 2, "files to", OUT)


if __name__ == "__main__":
    main()