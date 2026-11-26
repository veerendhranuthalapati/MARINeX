# ML V3 Phase 0.25 — Independent held-out operating-point evaluation

**Generated:** 2026-11-14T15:30:52Z  
**Preregistration:** `experiments/ml_v3/phase025_independent_evaluation/preregistration.json` (written before test metrics)

## A. Executive summary

Pre-registered, one-shot evaluation on **22** Cantarell test scenes. Four fixed model–threshold pairs; **no test threshold search**, no weight changes.

**Primary comparison (V3.3 @ 0.35 vs V3 @ 0.50):** V3.3 gains **+1.7 pp** micro recall (0.640 vs 0.623) but loses **−11.0 pp** precision (0.824 vs 0.934), **−2.7 pp** Dice (0.721 vs 0.748), and **+10.7k** FP pixels (15,714 vs 5,048).

**Classification:** **HIGHER RECALL, MATERIAL PRECISION COST** — not an independently supported alternative for production.

**V3 remains default champion @ 0.50:** **YES**

Validation transfer: V3.3 @ 0.35 on val had recall **0.810**; on test **0.640** — large gap; operating point did not fully generalise.

**Control finding:** V3 @ 0.35 on the **same** test (diagnostic only) achieves Dice **0.786**, recall **0.712** — stronger than V3.3 @ 0.35, indicating the candidate threshold is not unique to V3.3.

## B. Protocol

| Item | Value |
|------|--------|
| Mask policy | `positive_if_gt0_v1` (Cantarell; SOS ambiguous band not used here) |
| Tiling | 256 px, overlap 64, mean stitch |
| Threshold rule | `pred = (sigmoid_prob >= t)` |
| V3 SHA | `6bffa4388de2404cd48c70a0acbd0d6166e008ddd86eb69b2d6f16705ef73b6f` |
| V3.3 SHA | `41609a49a7f974799bb0f07e46920031830242701e51d968bca76978b24e3e68` |
| Test manifest SHA | `e2536cd9575db96cd5479e24c975d91fe9aa0ad2e60c55c0404c48e5b537e167` |

Historical V3 test @ 0.50 **reproduced** exactly vs `test_freeze.json`.

## C. Mask policy

Cantarell masks use values **{0,1,2}**; evaluation treats **>0** as oil (consistent with Phase 0.16–0.24). SOS **1–199 ambiguous** policy applies to SOS training data, not this benchmark.

## E. Four fixed configurations (micro)

| Config | Dice | IoU | Prec | Rec | FP px | FN px |
|--------|-----:|-----:|-----:|----:|------:|------:|
| **V3 @ 0.50** | 0.7476 | 0.5970 | 0.9343 | 0.6232 | 5,048 | 43,384 |
| **V3.3 @ 0.35** | 0.7206 | 0.5633 | 0.8243 | 0.6402 | 15,714 | 41,427 |
| V3.3 @ 0.50 | 0.6464 | 0.4776 | 0.9450 | 0.4912 | 3,289 | 58,571 |
| V3 @ 0.35 | 0.7864 | 0.6480 | 0.8779 | 0.7122 | 11,403 | 33,133 |

## F. Primary comparison (deltas V3.3@0.35 − V3@0.50)

| Metric | Δ |
|--------|---:|
| Dice | −0.0270 |
| IoU | −0.0337 |
| Precision | −0.1100 |
| Recall | +0.0170 |
| FP pixels | +10,666 |
| FN pixels | −1,957 |

## G–H. Tags on test

| Tag | Config | n scenes | Mean recall |
|-----|--------|---------:|------------:|
| small_slick | V3 @ 0.50 | 16 | 0.193 |
| small_slick | V3.3 @ 0.35 | 16 | **0.457** |
| thin_elongated | V3 @ 0.50 | 2 | 0.283 |
| thin_elongated | V3.3 @ 0.35 | 2 | **0.464** |

Small/thin tag recall **improves** on test at V3.3@0.35, but micro precision/Dice still favour V3@0.50 for the primary spill-detection trade-off.

## J. Bootstrap (paired, n=2000, seed 42)

Mean per-image recall difference (V3.3@0.35 − V3@0.50): **+0.20** (95% CI ~[0.12, 0.28]). Dice CI crosses zero; interpret cautiously with **n=22**.

## K. Validation → test (V3.3 @ 0.35)

| Metric | Val (phase 0.24) | Test | Δ |
|--------|-----------------:|-----:|--:|
| Recall | 0.810 | 0.640 | −0.170 |
| Precision | 0.447 | 0.824 | +0.377 |
| FP pixels | 548,776 | 15,714 | (scale differs; test is sparse-FG) |

Test FG prevalence ~1.09% vs ~2.66% on val — precision rises and recall falls relative to validation behaviour.

## M. Recommendation

- Keep **V3 @ 0.50** as champion.
- Treat **V3.3 @ 0.35** as experimental; do **not** change production threshold or checkpoint.
- Further work: separate validation of **V3 @ lower threshold** (diagnostic showed strong test Dice at 0.35) before any new operating-point proposal — still requires independent protocol, not test tuning.

## O. Artifacts

`experiments/ml_v3/phase025_independent_evaluation/` — preregistration, checkpoints, manifest, mask audit, `test_metrics.json`, `per_image_metrics.csv`, `bootstrap_results.json`, `category_metrics.json`, `test_prob_cache.npz`, `overlays/`.