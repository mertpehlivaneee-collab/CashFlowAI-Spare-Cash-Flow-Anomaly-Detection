# CashFlowAI Spare Delivery

This is a **SPARE / ALTERNATIVE** project. It is not the primary
next-week-EUR forecasting project.

## Problem

Predict whether an individual customer's next-week net bank-transaction cash
flow moves outside that customer's recent normal range:

```text
abs(target_net_eur - rolling_4_median_eur) > rolling_8_iqr_eur
```

The output is an anomaly probability and an alert decision, not a forecast of
the exact euro amount.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\01_Application\requirements.txt
.\01_Application\run_dashboard.ps1 -Python .\.venv\Scripts\python.exe
```

Open the URL printed by Streamlit.

## Final evaluation

- Model: tuned LightGBM binary classifier
- Final evaluation rows: 800,000
- Anomaly rate: 33.95%
- ROC-AUC: 0.8342
- PR-AUC: 0.7545
- Balanced accuracy: 0.7446
- Precision: 0.5638
- Recall: 0.8122
- F1: 0.6656
- Selected threshold: 0.2488

## Package map

- `01_Application/` — Streamlit dashboard
- `02_Model/` — selected model, feature schema and sample batch input
- `03_Results/` — metrics, threshold calibration, figures and predictions
- `04_Documentation/` — report, model card and problem definition
- `05_Screenshots/` — dashboard screenshots
- `06_Validation/` — package verification
- `07_Reproduction/` — non-deep-learning benchmark and training code

The data are synthetic. The test period remains locked.

For the complete English walkthrough, read
`04_Documentation/FINAL_EXPLANATION_REPORT.pdf`.
