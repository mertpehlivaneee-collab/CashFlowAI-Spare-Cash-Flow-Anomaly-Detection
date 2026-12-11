# CashFlowAI Spare Project - Comprehensive Explanation

## 1. Project identity

**SPARE / ALTERNATIVE PROJECT**

**Title:** CashFlowAI Spare: Personal Cash-Flow Anomaly Detection

**Spare repository:** https://github.com/mertpehlivaneee-collab/CashFlowAI-Spare-Cash-Flow-Anomaly-Detection

**Primary repository:** https://github.com/mertpehlivaneee-collab/CashFlowAI-Machine-Learning-for-Personal-Cash-Flow-Forecasting

This repository is independent of the primary exact next-week cash-flow
forecasting project. It is explicitly labeled as a spare alternative in the
repository description and README.

## 2. Problem definition

At forecast origin `t`, create a recent normal range:

```text
lower = four-week median net cash flow - eight-week IQR
upper = four-week median net cash flow + eight-week IQR
```

For target week `t + 1`:

```text
anomaly = 1 if actual net cash flow < lower or actual net cash flow > upper
anomaly = 0 otherwise
```

The model therefore predicts an unusual week, not an exact EUR amount. The
event is two-sided: unusually positive and unusually negative movements both
count as anomalies.

## 3. Why this problem

Earlier exact-amount experiments were limited by near-zero values, heavy tails
and extreme weekly events. The anomaly formulation provides:

- an interpretable binary business question;
- a balanced enough event rate for supervised learning;
- alert probabilities that can be thresholded by operational capacity;
- evaluation through ROC-AUC, PR-AUC, balanced accuracy, precision, recall and
  F1 rather than unstable percentage error near zero.

## 4. Data and leakage controls

- 100,000-customer frozen research sample.
- 64 past-only model features.
- Fit origins 7-59.
- Model-selection origins 60-71.
- Final training origins 7-71.
- Threshold calibration origins 73-79.
- Final evaluation origins 80-87.
- Chronological test period remains locked.

## 5. Model comparison and optimization

Twelve Optuna trials optimized LightGBM PR-AUC. The selected model was compared
with XGBoost, CatBoost, HistGradientBoosting and logistic regression using
identical model-selection rows.

| Model | ROC-AUC | PR-AUC | Balanced accuracy | F1 |
| --- | ---: | ---: | ---: | ---: |
| lightgbm | 0.8181 | 0.7011 | 0.6905 | 0.5574 |
| xgboost | 0.8160 | 0.6992 | 0.6901 | 0.5566 |
| hist_gradient_boosting | 0.8128 | 0.6921 | 0.6881 | 0.5533 |
| catboost | 0.8090 | 0.6867 | 0.6794 | 0.5364 |
| logistic_regression | 0.7692 | 0.6021 | 0.6423 | 0.4672 |

LightGBM won the predeclared PR-AUC comparison.

## 6. Final tuned model results

| Metric | Value |
| --- | ---: |
| Final evaluation rows | 800,000 |
| Anomaly rate | 33.9507% |
| ROC-AUC | 0.8342 |
| PR-AUC | 0.7545 |
| Brier score | 0.1494 |
| Balanced accuracy | 0.7446 |
| Precision | 0.5638 |
| Recall | 0.8122 |
| F1 | 0.6656 |
| Selected threshold | 0.248767 |

The selected threshold emphasizes recall. The dashboard therefore presents
false positives as a material, reviewable trade-off.

## 7. Dashboard walkthrough

1. **Overview** - headline metrics, model comparison and alert distribution.
2. **Risk Queue** - adjustable probability threshold and downloadable alerts.
3. **Customer Explorer** - customer risk history, actual cash flow and recent
   normal band.
4. **Model Performance** - threshold calibration and feature importance.
5. **Batch Scoring** - upload a 64-feature model-ready CSV.
6. **Methodology** - event definition, methods and limitations.

## 8. How to use the package

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r ./requirements.txt
./01_Application/run_dashboard.ps1 -Python ./.venv/Scripts/python.exe
```

## 9. Responsible use and limitations

- Data are synthetic.
- An anomaly is not proof of financial distress or insufficient balance.
- The model must not be used for credit scoring, overdraft decisions,
  eligibility or financial advice.
- Threshold performance depends on the target alert capacity.
- False positives are material.
- The chronological test period has not been evaluated.

## 10. Package contents

- `01_Application/` - Streamlit dashboard and data helpers.
- `02_Model/` - trained model, feature schema and sample input.
- `03_Results/` - metrics, threshold evidence, predictions and figures.
- `04_Documentation/` - reports and model card.
- `05_Screenshots/` - verified UI screenshots.
- `06_Validation/` - package verification.
- `07_Reproduction/` - non-deep-learning benchmark and final training code.
