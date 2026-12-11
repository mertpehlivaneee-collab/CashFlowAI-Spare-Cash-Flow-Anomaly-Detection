# CashFlowAI Spare — Cash-Flow Anomaly Detection

> **SPARE PROJECT:** This repository is an independent alternative to the
> primary CashFlowAI next-week cash-flow forecasting project.

## Research question

How accurately can machine-learning models identify whether an individual bank
customer's next-week net bank-transaction cash flow will fall outside that
customer's recent normal range, compared with simple baselines?

## Event definition

At forecast origin week `t`:

```text
normal range =
    rolling_4_median_net_cash_flow ± rolling_8_week_IQR
```

The target for week `t + 1` is `1` when actual net cash flow is strictly outside
that range and `0` otherwise.

## Selected model

Tuned LightGBM won the non-deep-learning comparison:

| Model | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| LightGBM | 0.8181 | 0.7011 |
| XGBoost | 0.8160 | 0.6992 |
| HistGradientBoosting | 0.8128 | 0.6921 |
| CatBoost | 0.8090 | 0.6867 |
| Logistic regression | 0.7692 | 0.6021 |

After full training and threshold calibration, final evaluation produced:

- ROC-AUC: **0.8342**
- PR-AUC: **0.7545**
- Balanced accuracy: **0.7446**
- Precision: **0.5638**
- Recall: **0.8122**
- F1: **0.6656**

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\01_Application\run_dashboard.ps1 -Python .\.venv\Scripts\python.exe
```

## Documentation

- `04_Documentation/TECHNICAL_REPORT.pdf`
- `04_Documentation/FINAL_EXPLANATION_REPORT.pdf`
- `04_Documentation/PROBLEM_RECOMMENDATION.pdf`
- `04_Documentation/MODEL_CARD.md`

## Limitations

Synthetic data only. An anomaly is not proof of financial distress, an
overdraft, insufficient balance, poor creditworthiness or eligibility for a
financial product. The academic test period remains locked.
