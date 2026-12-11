#!/usr/bin/env python3
"""Benchmark non-deep-learning models on candidate problem definitions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "problem_redesign"
TRAIN = ROOT / "v3/artifacts/r08/training_features_r08.parquet"
GROUPS = ROOT / "v3/manifests/r04_feature_groups.json"
COMPONENTS = ROOT / "v3/manifests/r08_component_feature_contract.json"
CONTRACT = WORKSPACE / "manifests/candidate_contract.json"
OUTPUT = WORKSPACE / "artifacts/candidate_benchmark"
PREDICTIONS = OUTPUT / "predictions.parquet"
SEED = 42


def _features() -> list[str]:
    groups = json.loads(GROUPS.read_text(encoding="utf-8"))
    components = json.loads(COMPONENTS.read_text(encoding="utf-8"))
    base = [
        feature
        for group in groups["pipelines"]["P6_full"]["groups"]
        for feature in groups["groups"][group]
    ]
    excluded = set(
        groups["pipelines"]["P7_redundancy_pruned"]["excluded"]
    )
    return [
        feature for feature in base if feature not in excluded
    ] + [
        feature
        for rows in components["new_feature_groups"].values()
        for feature in rows
    ]


def _metrics(actual: np.ndarray, probability: np.ndarray) -> dict:
    predicted = probability >= 0.5
    prevalence = float(actual.mean())
    average_precision = float(
        average_precision_score(actual, probability)
    )
    return {
        "rows": int(len(actual)),
        "positive_rate": prevalence,
        "roc_auc": float(roc_auc_score(actual, probability)),
        "average_precision": average_precision,
        "average_precision_lift": average_precision - prevalence,
        "brier_score": float(brier_score_loss(actual, probability)),
        "log_loss": float(
            log_loss(
                actual,
                np.clip(probability, 1e-6, 1 - 1e-6),
            )
        ),
        "accuracy_at_0_5": float(np.mean(predicted == actual)),
        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(actual, predicted)
        ),
        "precision_at_0_5": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall_at_0_5": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1_at_0_5": float(
            f1_score(actual, predicted, zero_division=0)
        ),
    }


def _scale_training(
    features: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    sample = features.iloc[
        np.linspace(
            0,
            len(features) - 1,
            num=min(500_000, len(features)),
            dtype=np.int64,
        )
    ].to_numpy(dtype=np.float32)
    center = np.median(sample, axis=0).astype(np.float32)
    q25 = np.quantile(sample, 0.25, axis=0).astype(np.float32)
    q75 = np.quantile(sample, 0.75, axis=0).astype(np.float32)
    scale = np.maximum(q75 - q25, 1e-3).astype(np.float32)
    train_x = features.to_numpy(dtype=np.float32)
    eval_x = evaluation.to_numpy(dtype=np.float32)
    for values in (train_x, eval_x):
        for start in range(0, len(values), 250_000):
            stop = min(start + 250_000, len(values))
            values[start:stop] -= center
            values[start:stop] /= scale
            np.clip(values[start:stop], -10.0, 10.0, out=values[start:stop])
    return train_x, eval_x


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if contract["test_access"] or contract["deep_learning_used"]:
        raise RuntimeError("Candidate benchmark contract is invalid")
    features = _features()
    if len(features) != 64:
        raise RuntimeError("Expected 64 frozen R08 features")
    columns = list(
        dict.fromkeys(
            [
                "client_id",
                "origin_week_index",
                "target_week_index",
                "target_net_eur",
                "rolling_4_median_eur",
                "rolling_8_iqr_eur",
            ]
            + features
        )
    )
    frame = pq.read_table(TRAIN, columns=columns).to_pandas()
    fit = frame[
        frame["origin_week_index"].between(7, 59)
    ].reset_index(drop=True)
    evaluation = frame[
        frame["origin_week_index"].between(60, 71)
    ].reset_index(drop=True)
    if len(evaluation) != 1_200_000:
        raise RuntimeError("Unexpected candidate evaluation rows")
    print(f"fit={len(fit):,} evaluation={len(evaluation):,}", flush=True)

    labels = {
        "negative_flow": (
            fit["target_net_eur"] < 0,
            evaluation["target_net_eur"] < 0,
        ),
        "relative_downside": (
            fit["target_net_eur"]
            < fit["rolling_4_median_eur"] - fit["rolling_8_iqr_eur"],
            evaluation["target_net_eur"]
            < evaluation["rolling_4_median_eur"]
            - evaluation["rolling_8_iqr_eur"],
        ),
        "large_deviation": (
            (
                fit["target_net_eur"] - fit["rolling_4_median_eur"]
            ).abs()
            > fit["rolling_8_iqr_eur"],
            (
                evaluation["target_net_eur"]
                - evaluation["rolling_4_median_eur"]
            ).abs()
            > evaluation["rolling_8_iqr_eur"],
        ),
    }
    train_scaled, eval_scaled = _scale_training(
        fit[features],
        evaluation[features],
    )
    train_raw = fit[features].to_numpy(dtype=np.float32)
    eval_raw = evaluation[features].to_numpy(dtype=np.float32)
    prediction_frame = evaluation[
        [
            "client_id",
            "origin_week_index",
            "target_week_index",
            "target_net_eur",
        ]
    ].copy()
    metric_rows = []
    runtime_rows = []
    for candidate, (fit_label, eval_label) in labels.items():
        actual = eval_label.to_numpy(dtype=np.int32)
        prevalence = np.full(len(actual), fit_label.mean(), dtype=float)
        metric_rows.append(
            {
                "candidate": candidate,
                "model": "prevalence_baseline",
                **_metrics(actual, prevalence),
            }
        )
        prediction_frame[f"{candidate}__prevalence_baseline"] = prevalence

        started = time.perf_counter()
        logistic = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-5,
            max_iter=15,
            tol=1e-4,
            shuffle=True,
            average=True,
            random_state=SEED,
        )
        logistic.fit(train_scaled, fit_label.to_numpy(dtype=np.int32))
        logistic_probability = logistic.predict_proba(eval_scaled)[:, 1]
        logistic_seconds = time.perf_counter() - started
        metric_rows.append(
            {
                "candidate": candidate,
                "model": "robust_scaled_logistic",
                **_metrics(actual, logistic_probability),
            }
        )
        prediction_frame[
            f"{candidate}__robust_scaled_logistic"
        ] = logistic_probability
        runtime_rows.append(
            {
                "candidate": candidate,
                "model": "robust_scaled_logistic",
                "seconds": logistic_seconds,
            }
        )

        started = time.perf_counter()
        lightgbm = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=60,
            max_depth=9,
            min_child_samples=102,
            subsample=0.75,
            colsample_bytree=0.65,
            reg_alpha=0.0,
            reg_lambda=0.62,
            random_state=SEED,
            n_jobs=4,
            verbosity=-1,
        )
        lightgbm.fit(train_raw, fit_label.to_numpy(dtype=np.int32))
        lightgbm_probability = lightgbm.predict_proba(eval_raw)[:, 1]
        lightgbm_seconds = time.perf_counter() - started
        metric_rows.append(
            {
                "candidate": candidate,
                "model": "lightgbm_binary",
                **_metrics(actual, lightgbm_probability),
            }
        )
        prediction_frame[
            f"{candidate}__lightgbm_binary"
        ] = lightgbm_probability
        runtime_rows.append(
            {
                "candidate": candidate,
                "model": "lightgbm_binary",
                "seconds": lightgbm_seconds,
            }
        )
        print(candidate, flush=True)

    metrics = pd.DataFrame(metric_rows).sort_values(
        ["candidate", "average_precision"],
        ascending=[True, False],
    )
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(
        OUTPUT / "runtime.csv",
        index=False,
    )
    prediction_frame.to_parquet(PREDICTIONS, index=False)
    summary = {
        "schema_version": "1.0",
        "status": "COMPLETE",
        "fit_rows": int(len(fit)),
        "evaluation_rows": int(len(evaluation)),
        "feature_count": len(features),
        "deep_learning_used": False,
        "test_accessed": False,
        "candidates": {
            candidate: {
                "fit_positive_rate": float(label[0].mean()),
                "evaluation_positive_rate": float(label[1].mean()),
            }
            for candidate, label in labels.items()
        },
        "metrics": metrics.to_dict("records"),
    }
    (OUTPUT / "candidate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
