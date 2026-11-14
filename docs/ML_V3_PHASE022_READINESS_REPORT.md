# ML V3 Phase 0.22 — V3.3 experiment readiness

**Generated:** 2026-11-13T20:10:00.041352+00:00

Audit-only — **no training authorised**.

## GO/NO-GO

**CONDITIONAL GO** — V3.3 experiment is **scientifically ready** (sampler dry-run + splits + exact acceptance criteria documented). **Do not execute on laptop unattended.** **NO-GO to start training in Phase 0.22** (this phase). V3 remains champion until a future run satisfies **all** acceptance gates.

## Task 1 — Learning-rate rationale

### Epoch history signals

| Run | LR | Epochs | Train loss Δ | Val Dice start | Val Dice max | Best epoch |
|-----|-----|--------|--------------|----------------|--------------|------------|
| V3 | 1e-05 | 20 | -0.4594 | 0.208 | 0.565 | 14 |
| V3.1 | 1e-05 | 6 | -0.0166 | 0.347 | 0.347 | 0 |
| V3.2 | 5e-06 | 9 | -0.0336 | 0.542 | 0.542 | 0 |

**Validation loss:** not logged in training loop (scene micro-metrics only).
**LR schedule:** none (constant AdamW).

V3.2 train loss fell over 9 epochs but val micro-Dice never exceeded epoch-0. This is not classic long-horizon underfitting from a tiny LR; it is immediate regression from the V3 manifold followed by failed recovery. Patience 8 stopped before any epoch beat 0.542 — stopping was correct for the chosen metric, not 'too soon' for recovery that never appeared.

### 3e-6 vs 5e-6

Adopt **3e-6** for V3.3 as a **conservative step from V3.2 (5e-6)** while pairing with **milder 92/5/2/1** mix. Retain **5e-6 as fallback** if V3.3 shows epoch-0 Dice within 0.01 of V3 but no recall gain after 12 epochs. Do not exceed 1e-5 without new evidence.

**For:**
- V3.2 at 5e-6 still moved val Dice 0.565→0.542 in one epoch — step size may be too large for sampler-shifted batches.
- V3 fine-tune needed ~15 epochs at 1e-5 to climb from poor epoch-1 val; V3.2 best-at-epoch-0 suggests destructive first steps, not insufficient total steps alone.

**Against / caveats:**
- No run at 3e-6 exists; lowering LR does not address V3.1-style sampling if boosts reintroduced.
- If first-epoch regression is dominated by sampler statistics, LR change only dampens damage magnitude — V3.3 mitigates via 92/5/2/1 not only LR.

## Task 2 — V3.3 sampler dry-run (deterministic, seed 42)

- Mutually exclusive: **True**
- Expected mass: natural **0.920**, small **0.050**, thin **0.020**, hard_neg **0.010**
- Simulated 1296 draws: {"natural": 0.9136, "small": 0.0525, "hard_negative": 0.0108, "thin": 0.0231}
- FG coverage (expected / sim): **0.01417** / **0.01449**
- Negative mass proxy: **0.733**; FG coverage per draw **0.014** (vs V3 weighted **0.034**, V3.1 **0.036**, V3.2 **0.019**)
- Small-tile mass: V3 **0.546** → V3.1 **0.632** → V3.2 **0.150** → V3.3 **0.050** (targeted mild uplift only)
- Max tile repeats (sim): **7**; max image draws **29**
- **No fg_boost** in weight construction.

JSON: `experiments/ml_v3/phase022_readiness/v33_sampler_dry_run.json`

## Task 3 — Acceptance criteria (exact V3 val baseline)

| Metric | Champion exact | V3.3 must beat / match |
|--------|----------------|-------------------------|
| Dice | **0.5652229506** | strictly greater |
| Precision | **0.4352066806** | ≥ (no worse) |
| Recall | **0.8060174751** | strictly greater |
| FP pixels | **573673** | controlled (≤ unless documented trade) |

All five rule groups in `acceptance_criteria.json` are **jointly required**. No post-hoc precision relaxation.

## Task 4 — Checkpoint & splits

- V3 SHA verified: **True**
- Splits: train **108**, val **43**, test **22** (locked)
- Dataset audit errors: **[]**

## Task 5 — Hardware

Use cloud GPU (A10/L4/T4) or cooled desktop. Do **not** run unattended V3.3 on RTX 3060 laptop until a **30+ min sustained load** stays below **86°C** with fewer than **10 pauses** — V3 logged **319** pause lines / max **87–88°C**; V3.2 had **44** pauses @ 88°C.

V3 watcher: pauses=319, paused_s=2030.1, max_temp_c=87.0
V3.2 watcher: pauses=44, paused_s=308.2, max_temp_c=88.0

## V3.3 config

`configs/training/cantarell_sos_small_slick_v33_PROPOSAL.yaml` — remains `PROPOSED_NOT_EXECUTED` until authorised.