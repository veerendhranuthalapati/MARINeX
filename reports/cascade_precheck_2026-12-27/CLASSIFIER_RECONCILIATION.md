# Classifier AUROC reconciliation | 27 December 2026

Two oil-versus-look-alike VAL AUROC figures exist for REAL_S1 scene classifiers. They are different models. Cascade results used the local figure.

## Colab run: 97.37%

| Item | Value |
|---|---|
| Reported figure | 0.9737006496751623, printed as 97.37% |
| Classifier version | `OilLookalikeClassifier`, protocol `scene256_v1_r1`, 12 epochs, seed 42, final epoch kept |
| Feature set | VH+VV |
| Training split | REAL_S1_V1 TRAIN, 1,798 products |
| Scoring rule | VAL oil versus look-alike AUROC of class-1 oil probability on 184 oil and 87 look-alike products; `sklearn.metrics.roc_auc_score` |
| Checkpoint choice | Final epoch 12. VAL was not used to pick the epoch |
| Threshold | Five-fold TRAIN out-of-fold, retain at least 97% of TRAIN oil products |

Evidence: `C:\Users\veere\Downloads\MARINeX_scene_results.zip` members `config.json`, `scene_metrics.json`, `frozen_gate.json`, `COMPLETE.json`, `VAL_predictions.csv`. Input pack: `reports/colab_scene_2026-12-26/MARINeX_SCENE_256.npz`. Notebook: `reports/colab_scene_2026-12-26/MARINeX_scene_classifier.ipynb`. Recomputed AUROC from `VAL_predictions.csv` matches 0.9737006496751623.

## Local run: 0.952

| Item | Value |
|---|---|
| Reported figure | 0.9521489255372313 |
| Classifier version | `OilLookalikeClassifier`, local cascade fit, 6 epochs, seed 42, best epoch 5 |
| Feature set | VH+VV |
| Training split | REAL_S1_V1 TRAIN, 1,798 products |
| Scoring rule | VAL oil versus look-alike AUROC of class-1 oil probability; `ml.evaluation.metrics.scene_score_auc` |
| Checkpoint choice | Epoch with the highest VAL oil-versus-look-alike AUROC |
| Threshold | TRAIN in-sample predictions, lowest cutoff with TRAIN look-alike flag rate ≤ 0.20 |

Evidence: `experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/metrics.json`, `train.log`, `val_proba.npz`, `checkpoint_best.pt`. Recomputed AUROC from `val_proba.npz` matches 0.9521489255372313. Checkpoint stem convolution is 2-channel.

## Which figure cascade RESULTS used

`reports/cascade_2026-12-26/RESULTS.md` used the local 0.952 classifier. The cascade runner loads `experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/checkpoint_best.pt`. Cascade summaries record `feature_mode=vh_vv` and `oil_threshold=0.12860147655010223`. The Colab 97.37% model was not loaded for those cascade scores.

## Why the figures differ

The Colab fit used a 256-pixel valid-mean pack, 12 epochs, flips and quarter turns, and the final epoch. The local fit used area-downsampled 2,048 cache scenes, 6 epochs, flips only, and VAL-selected epoch 5. Both used VH+VV, TRAIN fitting, and the same VAL oil-versus-look-alike AUROC rule.
