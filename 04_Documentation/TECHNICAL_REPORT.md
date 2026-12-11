# CashFlowAI Spare: Cash-Flow Anomaly Detection

## Executive summary

The spare project reformulates weekly cash-flow modelling from exact euro
forecasting to anomaly-risk classification.

The selected tuned LightGBM model identifies whether a customer's next-week
net bank-transaction cash flow will fall outside the customer's recent normal
range. On the final 800,000-row evaluation period it achieves ROC-AUC 0.8342,
PR-AUC 0.7545, balanced accuracy 0.7446, recall 0.8122 and F1 0.6656 at a
calibrated threshold of 0.2488.

## Problem formulation

At forecast origin week `t`, the recent normal range is:

```text
lower = rolling_4_median_net_cash_flow - rolling_8_week_IQR
upper = rolling_4_median_net_cash_flow + rolling_8_week_IQR
```

For target week `t + 1`:

```text
anomaly = 1 if target_net_cash_flow < lower or target_net_cash_flow > upper
anomaly = 0 otherwise
```

This detects material movement in either direction. The problem is therefore
an anomaly/risk alert task rather than financial advice or balance prediction.

## Data and leakage controls

- Synthetic LabX bank-transaction data
- 100,000-customer frozen research sample
- 64 past-only predictors
- Fit origins 7-59 used for hyperparameter search
- Model-selection origins 60-71
- Final training origins 7-71
- Threshold calibration origins 73-79
- Final evaluation origins 80-87
- Chronological test period remains locked

## Model selection

Twelve Optuna trials optimized LightGBM PR-AUC. The selected LightGBM model was
then compared with XGBoost, CatBoost, HistGradientBoosting and logistic
regression on identical model-selection rows.

| Model | ROC-AUC | PR-AUC | Balanced accuracy | F1 |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 0.8181 | 0.7011 | 0.6905 | 0.5574 |
| XGBoost | 0.8160 | 0.6992 | 0.6901 | 0.5566 |
| HistGradientBoosting | 0.8128 | 0.6921 | 0.6881 | 0.5533 |
| CatBoost | 0.8090 | 0.6867 | 0.6794 | 0.5364 |
| Logistic regression | 0.7692 | 0.6021 | 0.6423 | 0.4672 |

LightGBM was selected by the predeclared primary metric, PR-AUC.

## Threshold calibration

The deployment threshold was selected on a separate validation subperiod using
F1, with balanced accuracy as a tie-break. The selected threshold is 0.2488.

At that threshold, the final evaluation trades higher recall for lower
precision:

- Recall: 0.8122
- Precision: 0.5638
- False-negative rate: therefore low relative to a natural 0.5 threshold
- False-positive rate: material and visible in the dashboard

This is appropriate for an early-warning prototype only.

## Dashboard

The Streamlit application provides:

- Overview and headline metrics
- Risk queue with adjustable threshold
- Customer-level risk history
- Model performance and feature importance
- Model-ready batch scoring
- Methodology and limitations

## Ethical, social and legal considerations

- The dataset is synthetic.
- An anomaly is not a financial-distress diagnosis.
- The model must not be used for credit, overdraft, account-balance or
  eligibility decisions.
- Alerts require human review.
- The dashboard supports aggregate and pseudonymized analysis.
- No real customer banking data should be uploaded.

## Limitations

- The chronological test period remains locked.
- The target definition depends on rolling statistics and may treat zero-IQR
  customers sensitively.
- The operating threshold is calibration-dependent.
- False positives are material.
- Synthetic data cannot establish real-world reliability.
- Exact next-week euro forecasting remains the primary project; this is a
  spare alternative.
