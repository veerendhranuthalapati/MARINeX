"""
REAL_S1 research programme — Part 0–1 foundations and deliverable bootstrap.

Read-only audits + registry scan. Does not train, does not alter V1 split/manifest,
does not stop concurrent E5 unless --request-e5-status-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/real_s1/research_v2"
sys.path.insert(0, str(ROOT))

E5_ID = "e5_posweight26_seed42"
E5_DIR = ROOT / "experiments/real_s1" / E5_ID
SPLIT_HANDOFF = ROOT / "reports/real_s1/stage_c/SPLIT_LEAKAGE_HANDOFF.json"
GPU_SAFETY = ROOT / "configs/gpu_safety.yaml"


def _write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8")


def _write_csv(name: str, rows: List[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    if not rows:
        p.write_text("status\nNO_ROWS\n", encoding="utf-8")
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def e5_status() -> Dict[str, Any]:
    st: Dict[str, Any] = {"experiment_id": E5_ID, "scanned_utc": datetime.now(timezone.utc).isoformat()}
    for name in ("checkpoint_last.pt", "checkpoint_best.pt"):
        p = E5_DIR / "checkpoints" / name
        st[name] = {"exists": p.is_file(), "sha256": _sha256(p) if p.is_file() else None}
    gh = E5_DIR / "logs/gpu_health.jsonl"
    if gh.is_file():
        lines = [json.loads(x) for x in gh.read_text(encoding="utf-8").splitlines() if x.strip()]
        if lines:
            last = lines[-1]
            st["telemetry"] = {
                "samples": len(lines),
                "last_epoch": last.get("epoch"),
                "last_global_step": last.get("global_step"),
                "last_stage": last.get("stage"),
                "last_temp_c": last.get("temperature_c"),
            }
    else:
        st["telemetry"] = None
    summ = ROOT / "reports/real_s1_eval" / E5_ID / "checkpoint_best" / "summary.json"
    st["full_val_eval"] = summ.is_file()
    st["policy"] = (
        "PRESERVE_AS_HISTORICAL_E5"
        if st["telemetry"] and (st["telemetry"].get("last_global_step") or 0) > 10
        else "INCOMPLETE_OR_IDLE"
    )
    return st


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def v2_duplicate_audit() -> List[dict]:
    from ml.data.real.dataset_setup import duplicate_audit_development, load_split_assignments

    df = duplicate_audit_development()
    assign = load_split_assignments()
    rows = df.to_dict("records") if len(df) else []
    proposal: List[dict] = []
    if SPLIT_HANDOFF.is_file():
        handoff = json.loads(SPLIT_HANDOFF.read_text(encoding="utf-8"))
        for ex in handoff.get("excluded_from_train_only", []):
            proposal.append(
                {
                    "sample_id": ex["sample_id"],
                    "v1_split": ex.get("split"),
                    "v2_status": "proposed_exclude_train",
                    "reason": ex.get("reason"),
                    "source": "SPLIT_LEAKAGE_HANDOFF.json",
                }
            )
        for pair in handoff.get("duplicate_pairs", []):
            for sid in pair.get("sample_ids", []):
                if not any(p["sample_id"] == sid for p in proposal):
                    proposal.append(
                        {
                            "sample_id": sid,
                            "v1_split": assign.get(sid, ""),
                            "v2_status": "requires_adjudication",
                            "reason": pair.get("kind"),
                            "source": "duplicate_pair",
                        }
                    )
    cross = [r for r in rows if r.get("cross_split")]
    for r in cross:
        for sid in str(r.get("sample_ids", "")).split(";"):
            if sid and not any(p["sample_id"] == sid for p in proposal):
                proposal.append(
                    {
                        "sample_id": sid,
                        "v1_split": assign.get(sid, ""),
                        "v2_status": "requires_adjudication",
                        "reason": r.get("kind"),
                        "source": "cache_duplicate_audit",
                    }
                )
    _write_csv("REAL_S1_V2_EXCLUSION_PROPOSAL.csv", proposal)
    return rows


def max_zero_audit() -> List[dict]:
    from ml.data.real.dataset_setup import read_cache_index, load_split_assignments

    index = read_cache_index()
    assign = load_split_assignments()
    rows = []
    for sid, info in index.items():
        try:
            vmin = float(info.get("val_min", "nan"))
            vmax = float(info.get("val_max", "nan"))
        except ValueError:
            vmin = vmax = float("nan")
        category = "unknown"
        if vmin == vmax == 0.0:
            category = "all_zero_dynamic_range"
        elif vmax <= -49.0 and vmin <= -49.0:
            category = "saturated_low_clip_candidate"
        elif info.get("has_nan") == "True":
            category = "has_nan_flag"
        rows.append(
            {
                "sample_id": sid,
                "split": assign.get(sid, ""),
                "val_min": info.get("val_min", ""),
                "val_max": info.get("val_max", ""),
                "val_mean": info.get("val_mean", ""),
                "category": category,
            }
        )
    counts = Counter(r["category"] for r in rows)
    md = """# Max-zero / radiometry flags (cache index)

Source: `$MARINEX_DATA_ROOT` cache index metadata (Stage A used full NPZ probes; this pass uses index fields).

| Category | Count |
|----------|------:|
"""
    for k, v in sorted(counts.items()):
        md += "| %s | %d |\n" % (k, v)
    md += """
**Policy:** Do not auto-drop. Confirmed exclusions belong in REAL_S1_V2 spec with per-sample reasons.
Stage A reported **205** max-zero-flag scenes from NPZ statistics; reconcile by running bounded NPZ spot-checks before V2 freeze.
"""
    _write("MAX_ZERO_SCENE_AUDIT.md", md)
    _write_csv("MAX_ZERO_SCENE_INDEX.csv", rows)
    return rows


def channel_provenance() -> str:
    text = """# Channel ordering verification (REAL_S1)

## Documented convention
- `ml/data/real/dataset.py`: channel 0 = **VV**, channel 1 = **VH** (2048×2048×2 Sigma0 dB).

## Independent physical verification
- **NOT YET MEASURED** across the full 2,570-scene NPZ cache.
- Zenodo archive member names and preprocessing logs should be sampled before V2 official runs.

## Policy
- Do not swap channels without provenance evidence.
- P0 preprocessing keeps existing clip [-50, 10] dB (`ml/data/real/dataset.py` / transforms).

## Next step
- Sample ≥30 scenes stratified by class; compare against source TIFF metadata where available; record in `CHANNEL_VERIFICATION.csv`.
"""
    _write("CHANNEL_VERIFICATION.md", text)
    return text


def harness_map() -> str:
    return """# Training harness map (extend, do not fork)

| Concern | Location |
|---------|----------|
| Entry CLI | `scripts/real_s1_train.py` |
| Model init | `build_model("unet", ...)` + `torch.manual_seed(seed)`; resume loads checkpoint |
| Optimizer | `torch.optim.AdamW` (weight_decay=1e-4); no factory yet — **to add** for O1–O4 |
| Scheduler | `CosineAnnealingLR` unless `--constant-lr` |
| Loss | `BCEWithDiceLoss` in `real_s1_train.py` |
| Sampler | `RealS1CropDataset` in `ml/data/real/dataset.py` |
| DataLoader | constructed in `train_experiment`; workers from CLI |
| Grad accum | `resolve_batch_size` / `grad_accumulation` in config |
| Checkpoints | atomic tmp+replace; `checkpoint_last.pt`, `checkpoint_best.pt` |
| Resume | `--resume`; `apply_campaign_resume`; **no silent warm-start** if `--new` |
| Early stop | patience on selection metric |
| VAL selection | `--selection full_val` → lexicographic AP_grid protocol (`docs/REAL_S1_OFFICIAL_MODEL_SELECTION.md`) |
| GPU safety | `ml/utils/gpu_safety.py` + `configs/gpu_safety.yaml` (86/80/90°C) |
| Eval | `scripts/real_s1_eval_checkpoint.py` → `reports/real_s1_eval/` |
| Research hooks | `ml/training/research/` (registry, lr_finder) |

**B0 policy:** new experiment IDs only; random init; never load E0/E5 weights for research baseline.
"""


def research_roadmap(e5: Dict[str, Any]) -> str:
    tel = e5.get("telemetry") or {}
    e5_line = (
        "E5 (`e5_posweight26_seed42`) is **active with meaningful progress** "
        "(epoch %s, step %s). Preserve; do not start a second trainer."
        % (tel.get("last_epoch"), tel.get("last_global_step"))
        if e5.get("policy") == "PRESERVE_AS_HISTORICAL_E5"
        else "E5 status: see `E0_E5_TRANSITION.md`."
    )
    return f"""# REAL_S1 research programme roadmap (V2)

## Mission alignment
Optimise oil detection, reduce look-alike FPs, retain small slicks, calibrate probabilities, full VAL selection — not Dice alone.

## Phase 0 — Preserve & transition ✅ (this commit)
- Historical Stage A–C+, E0 checkpoints, V1 split/manifest immutable.
- {e5_line}
- Harness inventory documented.

## Phase 1 — Dataset foundation (in progress)
1. `REAL_S1_V2_EXCLUSION_PROPOSAL.csv` from duplicate audit + Stage C handoff.
2. Max-zero / radiometry audit (`MAX_ZERO_SCENE_INDEX.csv`).
3. Channel verification sampling (pending).
4. Freeze `REAL_S1_V2` manifest + `real_s1_v2_split.json` **after** adjudication — block official comparisons until then.
5. Preprocessing registry P0–P5 (single change per experiment).

## Phase 2 — Baseline reconstruction
- **B0_REAL_S1_UNET_SEED42** random init, P0, full VAL, V2 when ready (else V1 with documented exclusions frozen).
- Replicates: seeds 123, 777.

## Phase 3–6 — Screening → promotion
- LR finder per optimizer (`ml/training/research/lr_finder.py`).
- Coarse log-spaced LR screens (limited epochs, not final claims).
- Optimizer leaderboard (AdamW, SGD+Nesterov, Lion, optional RAdam).
- Gradient diagnostics module (to implement in `ml/training/research/gradient_diag.py`).
- Weight decay + scheduler ablations on finalists.

## Phase 7–8 — Loss & sampling
- L0–L5 sequential ablations; E5 remains historical pos_weight=26 point.

## Phase 9–12 — Architecture, ensemble, calibration, multitask design
- Only after strong U-Net finalists.
- Ensembles require complementarity analysis first.

## Execution rules
- Sequential GPU jobs; thermal limits unchanged.
- Registry row for every run (`EXPERIMENT_REGISTRY.csv`).
- Promote configs only on **full 386-scene VAL** evidence.

## Immediate next actions
1. Complete V2 adjudication workshop on duplicate pairs (no invented replacements).
2. Spot-check max-zero NPZ scenes (bounded batch).
3. Implement optimizer factory + `--optimizer` CLI (minimal diff to `real_s1_train.py`).
4. Run B0 seed 42 smoke → full budget when V2 frozen.
5. After E5 completes: full-VAL eval only; archive under historical E5, not research baseline.
"""


def e0_e5_transition(e5: Dict[str, Any]) -> str:
    tel = e5.get("telemetry") or {}
    return f"""# E0 / E5 transition (pre-research)

## E0 official baseline (historical)
- Experiment: `full_20261105_slow_seed42`
- Selection: subset VAL during training; full VAL eval documented AP_grid **0.1149**
- **Not** the research programme baseline (B0 uses random init + V2 when ready).

## E5 controlled intervention (historical / in flight)
- Experiment: `e5_posweight26_seed42`
- Intended diff: `pos_weight=26` vs E0 ~69.91; full VAL selection in training
- Telemetry samples: {tel.get('samples', 'n/a')}
- Last epoch / step: {tel.get('last_epoch')} / {tel.get('last_global_step')}
- Last stage: {tel.get('last_stage')} (temp {tel.get('last_temp_c')}°C)
- Checkpoints: last={(e5.get('checkpoint_last.pt') or {}).get('exists')}, best={(e5.get('checkpoint_best.pt') or {}).get('exists')}
- Full VAL eval done: {e5.get('full_val_eval')}

## Policy
- **Do not** kill during checkpoint write; use trainer graceful stop if restart required.
- **Do not** reuse E5 weights as B0 initialization.
- **Do not** run concurrent training with E5.
"""


def placeholders() -> None:
    stubs = {
        "LR_FINDER_REPORT.md": "# LR finder\n\n**PENDING** — run per-optimizer after B0 harness wires `scripts/real_s1_lr_finder.py`.\n",
        "GRADIENT_DIAGNOSTICS.md": "# Gradient diagnostics\n\n**PENDING** — implement `gradient_diag.py` hooks in training loop.\n",
        "BATCH_SIZE_ANALYSIS.csv": "status\nPENDING\n",
        "OPTIMIZER_LEADERBOARD.csv": "optimizer,lr,seed,ap_grid,lookalike_fpr,status\n",
        "WEIGHT_DECAY_AND_SCHEDULER.md": "# Weight decay & scheduler\n\n**PENDING** — after optimizer LR finalists.\n",
        "LOSS_ABLATION_REPORT.md": "# Loss ablation\n\n**PENDING** — sequential L0–L5 after B0.\n",
        "SAMPLER_ABLATION_REPORT.md": "# Sampler ablation\n\n**PENDING** — reproduce C0 stats then S0–S6.\n",
        "ARCHITECTURE_LEADERBOARD.csv": "architecture,params,ap_grid,status\n",
        "ENSEMBLE_COMPARISON.csv": "ensemble_id,method,ap_grid,status\n",
        "MODEL_COMPLEMENTARITY.md": "# Model complementarity\n\n**PENDING** — after finalist pool with full VAL eval.\n",
        "PREDICTION_SYSTEM_DESIGN.md": "# Multi-task prediction system\n\nSee Stage C+ multitask notes; pixel look-alike labels **not** fabricated.\n",
        "THRESHOLD_AND_CALIBRATION.md": "# Threshold & calibration\n\nUse full `by_threshold` sweep in eval `summary.json`; LOCKED_TEST untouched.\n",
        "FINAL_RESEARCH_RECOMMENDATION.md": "# Final recommendation\n\n**PENDING** — programme not complete.\n",
    }
    for name, body in stubs.items():
        p = OUT / name
        if not p.exists() or p.stat().st_size < 20:
            _write(name, body)


def compute_thermal_report() -> None:
    import yaml

    cfg = yaml.safe_load(GPU_SAFETY.read_text(encoding="utf-8"))
    md = f"""# Compute & thermal policy

Device: **NVIDIA GeForce RTX 3060 Laptop GPU** (~6 GB VRAM).

| Setting | Value |
|---------|------:|
| pause_c | {cfg.get('pause_c')} |
| resume_c | {cfg.get('resume_c')} |
| emergency_stop_c | {cfg.get('emergency_stop_c')} |
| max_pause_s | {cfg.get('max_pause_s')} |
| resume_stable_s | {cfg.get('resume_stable_s')} |

Training: **sequential only**. AMP tested separately from optimizer studies.

See also `reports/real_s1/pre_e5/GPU_PREFLIGHT.json` snapshot.
"""
    _write("COMPUTE_AND_THERMAL_REPORT.md", md)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    e5 = e5_status()
    _write("E0_E5_TRANSITION.md", e0_e5_transition(e5))
    dup_rows = v2_duplicate_audit()
    max_zero_audit()
    channel_provenance()
    _write("BASELINE_RECONSTRUCTION.md", harness_map() + "\n\n## B0 status\n\n**NOT STARTED** — awaiting REAL_S1_V2 freeze.\n")
    _write("RESEARCH_ROADMAP.md", research_roadmap(e5))
    from ml.training.research.registry import write_registry_csv

    write_registry_csv(OUT / "EXPERIMENT_REGISTRY.csv")
    compute_thermal_report()
    placeholders()
    _write(
        "DATASET_V2_STATUS.md",
        """# REAL_S1_V2 dataset status

**V1 frozen** for history. **V2 not official** until manifest + split signed.

Duplicate audit rows: %d  
Exclusion proposals: see `REAL_S1_V2_EXCLUSION_PROPOSAL.csv`.

TEST and LOCKED_TEST must not be used for training/tuning. Confirmed TRAIN/TEST duplicate documented in Stage C handoff.
"""
        % len(dup_rows),
    )
    print("research_v2 foundation ->", OUT)
    print("E5 policy:", e5.get("policy"), "eval:", e5.get("full_val_eval"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())