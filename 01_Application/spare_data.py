"""Data helpers for the spare CashFlowAI anomaly dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


APP_ROOT = Path(__file__).resolve().parent


def package_root() -> Path:
    configured = os.environ.get("CASHFLOWAI_SPARE_ROOT")
    return Path(configured) if configured else APP_ROOT.parent


def load_summary() -> dict:
    return json.loads(
        (package_root() / "03_Results/final_model_summary.json").read_text(
            encoding="utf-8"
        )
    )


def load_dashboard_sample() -> pd.DataFrame:
    return pq.read_table(
        package_root() / "03_Results/dashboard_sample.parquet"
    ).to_pandas()


def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(
        package_root() / "03_Results/model_selection_metrics.csv"
    )


def load_threshold_calibration() -> pd.DataFrame:
    return pd.read_csv(
        package_root() / "03_Results/threshold_calibration.csv"
    )


def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(
        package_root() / "03_Results/feature_importance.csv"
    )


def load_feature_schema() -> dict:
    return json.loads(
        (package_root() / "02_Model/feature_schema.json").read_text(
            encoding="utf-8"
        )
    )


def load_final_predictions(columns: list[str] | None = None) -> pd.DataFrame:
    return pq.read_table(
        package_root() / "03_Results/final_validation_predictions.parquet",
        columns=columns,
    ).to_pandas()
