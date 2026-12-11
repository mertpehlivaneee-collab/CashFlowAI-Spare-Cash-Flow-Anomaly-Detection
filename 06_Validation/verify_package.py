#!/usr/bin/env python3
"""Verify the spare anomaly-detection package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    required = [
        "01_Application/app.py",
        "01_Application/run_dashboard.ps1",
        "02_Model/lgbm_anomaly.txt",
        "02_Model/feature_schema.json",
        "03_Results/final_model_summary.json",
        "03_Results/dashboard_sample.parquet",
        "03_Results/model_selection_metrics.csv",
        "04_Documentation/TECHNICAL_REPORT.pdf",
        "04_Documentation/FINAL_EXPLANATION_REPORT.pdf",
        "06_Validation/LANGUAGE_AND_REPOSITORY_VERIFICATION.md",
    ]
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")
    summary = json.loads(
        (ROOT / "03_Results/final_model_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["final_metrics"]["rows"] == 800_000
    assert summary["final_metrics"]["roc_auc"] > 0.83
    assert summary["final_metrics"]["average_precision"] > 0.75
    assert summary["test_accessed"] is False
    schema = json.loads(
        (ROOT / "02_Model/feature_schema.json").read_text(encoding="utf-8")
    )
    booster = lgb.Booster(
        model_file=str(ROOT / "02_Model/lgbm_anomaly.txt")
    )
    assert booster.num_feature() == len(schema["features"]) == 64
    sample = pq.read_table(
        ROOT / "03_Results/dashboard_sample.parquet"
    ).to_pandas()
    assert sample["pseudonym"].nunique() == 5_000
    assert sample["probability"].between(0, 1).all()
    manifest = ROOT / "MANIFEST.json"
    if manifest.is_file():
        inventory = json.loads(manifest.read_text(encoding="utf-8"))
        for item in inventory["files"]:
            path = ROOT / item["path"]
            assert path.stat().st_size == item["size_bytes"]
            assert _sha256(path) == item["sha256"]
    print(
        json.dumps(
            {
                "status": "PASS",
                "dashboard_customers": 5_000,
                "feature_count": 64,
                "final_roc_auc": summary["final_metrics"]["roc_auc"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
