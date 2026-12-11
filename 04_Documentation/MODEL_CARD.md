# Spare Model Card

## Problem

Predict whether:

`abs(target_net_eur - rolling_4_median_eur) > rolling_8_iqr_eur`

## Model

- LightGBM binary classifier
- 64 past-only predictors
- Selected through 12 Optuna trials and compared with XGBoost, CatBoost,
  HistGradientBoosting and logistic regression
- Deployment threshold: `0.248767`

## Final Evaluation

- Rows: 800,000
- Positive rate: 33.9507%
- ROC-AUC: 0.8342
- PR-AUC: 0.7545
- Balanced accuracy: 0.7446
- Precision: 0.5638
- Recall: 0.8122
- F1: 0.6656

## Limitations

Synthetic data only. The test period remains locked. An anomaly does not imply
financial distress, overdraft, poor creditworthiness or insufficient balance.
