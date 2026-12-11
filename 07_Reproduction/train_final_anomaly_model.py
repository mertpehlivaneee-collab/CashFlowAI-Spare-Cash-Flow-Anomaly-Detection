#!/usr/bin/env python3
"""Optimize and finalize the independent cash-flow anomaly classifier."""

from __future__ import annotations

import json
import time
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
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
VALIDATION = ROOT / "v3/artifacts/r08/validation_features_r08.parquet"
GROUPS = ROOT / "v3/manifests/r04_feature_groups.json"
COMPONENTS = ROOT / "v3/manifests/r08_component_feature_contract.json"
SAMPLE = ROOT / "v3/artifacts/r03a/sample_manifest.parquet"
CONTRACT = WORKSPACE / "manifests/candidate_contract.json"
OUTPUT = WORKSPACE / "artifacts/final_model"
MODELS = OUTPUT / "models"
OPTUNA_DB = OUTPUT / "lightgbm_tuning.sqlite3"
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


def _labels(frame: pd.DataFrame) -> np.ndarray:
    return (
        (
            frame["target_net_eur"] - frame["rolling_4_median_eur"]
        ).abs()
        > frame["rolling_8_iqr_eur"]
    ).to_numpy(dtype=np.int8)


def _metrics(actual: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = probability >= threshold
    prevalence = float(actual.mean())
    average_precision = float(average_precision_score(actual, probability))
    return {
        "rows": int(len(actual)),
        "positive_rate": prevalence,
        "roc_auc": float(roc_auc_score(actual, probability)),
        "average_precision": average_precision,
        "average_precision_lift": average_precision - prevalence,
        "brier_score": float(brier_score_loss(actual, probability)),
        "log_loss": float(
            log_loss(actual, np.clip(probability, 1e-6, 1 - 1e-6))
        ),
        "threshold": float(threshold),
        "accuracy": float(np.mean(predicted == actual)),
        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
    }


def _scale_for_logistic(
    fit_x: np.ndarray,
    eval_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sample = fit_x[
        np.linspace(0, len(fit_x) - 1, num=500_000, dtype=np.int64)
    ]
    center = np.median(sample, axis=0).astype(np.float32)
    q25 = np.quantile(sample, 0.25, axis=0).astype(np.float32)
    q75 = np.quantile(sample, 0.75, axis=0).astype(np.float32)
    scale = np.maximum(q75 - q25, 1e-3).astype(np.float32)
    fit_scaled = fit_x.copy()
    eval_scaled = eval_x.copy()
    for values in (fit_scaled, eval_scaled):
        for start in range(0, len(values), 250_000):
            stop = min(start + 250_000, len(values))
            values[start:stop] -= center
            values[start:stop] /= scale
            np.clip(values[start:stop], -10.0, 10.0, out=values[start:stop])
    return fit_scaled, eval_scaled


def _tune_lightgbm(
    fit_x: np.ndarray,
    fit_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    fit_indices = rng.choice(len(fit_x), size=1_500_000, replace=False)
    eval_indices = rng.choice(len(eval_x), size=300_000, replace=False)
    search_x = fit_x[fit_indices]
    search_y = fit_y[fit_indices]
    valid_x = eval_x[eval_indices]
    valid_y = eval_y[eval_indices]

    def objective(trial: optuna.Trial) -> float:
        parameters = {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.015, 0.10, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 16, 96, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 30, 220
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.65, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.55, 0.95
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-8, 2.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-8, 10.0, log=True
            ),
            "random_state": SEED,
            "n_jobs": 4,
            "verbosity": -1,
        }
        model = lgb.LGBMClassifier(
            n_estimators=350,
            subsample_freq=1,
            **parameters,
        )
        model.fit(search_x, search_y)
        probability = model.predict_proba(valid_x)[:, 1]
        return float(average_precision_score(valid_y, probability))

    study = optuna.create_study(
        study_name="large_deviation_lightgbm",
        storage=f"sqlite:///{OPTUNA_DB.as_posix()}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    completed = len(
        [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]
    )
    if completed < 12:
        study.optimize(objective, n_trials=12 - completed)
    history = pd.DataFrame(
        [
            {
                "trial": trial.number,
                "state": trial.state.name,
                "average_precision": trial.value,
                **trial.params,
            }
            for trial in study.trials
        ]
    )
    return dict(study.best_params), history


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    features = _features()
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
    training = pq.read_table(TRAIN, columns=columns).to_pandas()
    validation = pq.read_table(VALIDATION, columns=columns).to_pandas()
    fit = training[training["origin_week_index"].between(7, 59)].reset_index(drop=True)
    model_selection = training[
        training["origin_week_index"].between(60, 71)
    ].reset_index(drop=True)
    all_train = training[
        training["origin_week_index"].between(7, 71)
    ].reset_index(drop=True)
    calibration = validation[
        validation["origin_week_index"].between(73, 79)
    ].reset_index(drop=True)
    final_eval = validation[
        validation["origin_week_index"].between(80, 87)
    ].reset_index(drop=True)
    fit_y = _labels(fit)
    selection_y = _labels(model_selection)
    train_y = _labels(all_train)
    calibration_y = _labels(calibration)
    eval_y = _labels(final_eval)
    fit_x = fit[features].to_numpy(dtype=np.float32)
    selection_x = model_selection[features].to_numpy(dtype=np.float32)
    train_x = all_train[features].to_numpy(dtype=np.float32)
    calibration_x = calibration[features].to_numpy(dtype=np.float32)
    eval_x = final_eval[features].to_numpy(dtype=np.float32)
    print(
        f"fit={len(fit):,} selection={len(model_selection):,} "
        f"train={len(all_train):,} calibration={len(calibration):,} "
        f"eval={len(final_eval):,}",
        flush=True,
    )

    best_params, tuning_history = _tune_lightgbm(
        fit_x,
        fit_y,
        selection_x,
        selection_y,
    )
    tuning_history.to_csv(OUTPUT / "lightgbm_tuning_history.csv", index=False)
    (OUTPUT / "lightgbm_best_parameters.json").write_text(
        json.dumps(best_params, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    model_rows = []
    comparison_probabilities = {}

    started = time.perf_counter()
    lightgbm = lgb.LGBMClassifier(
        n_estimators=450,
        subsample_freq=1,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1,
        **best_params,
    )
    lightgbm.fit(fit_x, fit_y)
    probability = lightgbm.predict_proba(selection_x)[:, 1]
    comparison_probabilities["lightgbm"] = probability
    model_rows.append(
        {
            "model": "lightgbm",
            "seconds": time.perf_counter() - started,
            **_metrics(selection_y, probability),
        }
    )

    started = time.perf_counter()
    xgboost = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.045,
        subsample=0.80,
        colsample_bytree=0.75,
        min_child_weight=20,
        reg_alpha=0.01,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=SEED,
        n_jobs=4,
    )
    xgboost.fit(fit_x, fit_y)
    probability = xgboost.predict_proba(selection_x)[:, 1]
    comparison_probabilities["xgboost"] = probability
    model_rows.append(
        {
            "model": "xgboost",
            "seconds": time.perf_counter() - started,
            **_metrics(selection_y, probability),
        }
    )

    started = time.perf_counter()
    catboost = cb.CatBoostClassifier(
        iterations=400,
        depth=7,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=SEED,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    catboost.fit(fit_x, fit_y)
    probability = catboost.predict_proba(selection_x)[:, 1]
    comparison_probabilities["catboost"] = probability
    model_rows.append(
        {
            "model": "catboost",
            "seconds": time.perf_counter() - started,
            **_metrics(selection_y, probability),
        }
    )

    started = time.perf_counter()
    hist = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=SEED,
    )
    hist.fit(fit_x, fit_y)
    probability = hist.predict_proba(selection_x)[:, 1]
    comparison_probabilities["hist_gradient_boosting"] = probability
    model_rows.append(
        {
            "model": "hist_gradient_boosting",
            "seconds": time.perf_counter() - started,
            **_metrics(selection_y, probability),
        }
    )

    started = time.perf_counter()
    fit_scaled, selection_scaled = _scale_for_logistic(fit_x, selection_x)
    logistic = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        max_iter=30,
        tol=1e-3,
        shuffle=True,
        average=True,
        random_state=SEED,
    )
    logistic.fit(fit_scaled, fit_y)
    probability = logistic.predict_proba(selection_scaled)[:, 1]
    comparison_probabilities["logistic_regression"] = probability
    model_rows.append(
        {
            "model": "logistic_regression",
            "seconds": time.perf_counter() - started,
            **_metrics(selection_y, probability),
        }
    )

    comparison = pd.DataFrame(model_rows).sort_values(
        ["average_precision", "roc_auc", "model"],
        ascending=[False, False, True],
    )
    comparison.to_csv(OUTPUT / "model_selection_metrics.csv", index=False)
    selected_name = comparison.iloc[0]["model"]
    if selected_name != "lightgbm":
        raise RuntimeError(
            "The deployment pipeline is frozen for LightGBM; "
            f"unexpected winner: {selected_name}"
        )

    final_model = lgb.LGBMClassifier(
        n_estimators=450,
        subsample_freq=1,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1,
        **best_params,
    )
    final_model.fit(train_x, train_y)
    model_path = MODELS / "lgbm_anomaly.txt"
    final_model.booster_.save_model(str(model_path))
    calibration_probability = final_model.predict_proba(calibration_x)[:, 1]
    thresholds = np.unique(
        np.concatenate(
            (
                np.array([0.5]),
                np.quantile(
                    calibration_probability,
                    np.linspace(0.05, 0.95, 91),
                ),
            )
        )
    )
    threshold_rows = []
    for threshold in thresholds:
        values = _metrics(calibration_y, calibration_probability, float(threshold))
        threshold_rows.append(values)
    threshold_table = pd.DataFrame(threshold_rows)
    best_threshold = threshold_table.sort_values(
        ["f1", "balanced_accuracy", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]["threshold"]
    threshold_table.to_csv(OUTPUT / "threshold_calibration.csv", index=False)

    eval_probability = final_model.predict_proba(eval_x)[:, 1]
    final_metrics = _metrics(eval_y, eval_probability, float(best_threshold))
    final_predictions = final_eval[
        ["client_id", "origin_week_index", "target_week_index", "target_net_eur"]
    ].copy()
    final_predictions["probability"] = eval_probability
    final_predictions["predicted_anomaly"] = (
        eval_probability >= float(best_threshold)
    ).astype(np.int8)
    final_predictions["actual_anomaly"] = eval_y
    final_predictions.pipe(
        lambda frame: frame.merge(
            pq.read_table(
                SAMPLE,
                columns=["client_id", "stratum"],
            ).to_pandas(),
            on="client_id",
            how="left",
            validate="many_to_one",
        )
    ).to_parquet(
        OUTPUT / "final_validation_predictions.parquet",
        index=False,
    )

    per_customer = (
        final_predictions.assign(
            absolute_probability_error=(
                final_predictions["probability"]
                - final_predictions["actual_anomaly"]
            ).abs()
        )
        .groupby("client_id")
        .agg(
            rows=("actual_anomaly", "size"),
            actual_anomaly_rate=("actual_anomaly", "mean"),
            mean_probability=("probability", "mean"),
            mean_probability_error=("absolute_probability_error", "mean"),
        )
        .reset_index()
    )
    per_customer.to_csv(OUTPUT / "per_customer_metrics.csv", index=False)
    summary = {
        "schema_version": "1.0",
        "status": "COMPLETE_WITH_LIMITATIONS",
        "problem": "large_deviation_next_week",
        "labels": {
            "fit_positive_rate": float(fit_y.mean()),
            "selection_positive_rate": float(selection_y.mean()),
            "calibration_positive_rate": float(calibration_y.mean()),
            "final_evaluation_positive_rate": float(eval_y.mean()),
        },
        "row_counts": {
            "fit": len(fit),
            "model_selection": len(model_selection),
            "final_training": len(all_train),
            "threshold_calibration": len(calibration),
            "final_evaluation": len(final_eval),
        },
        "selected_model": "lightgbm",
        "best_parameters": best_params,
        "selection_metrics": comparison.to_dict("records"),
        "selected_threshold": float(best_threshold),
        "final_metrics": final_metrics,
        "feature_count": len(features),
        "model_path": str(model_path.relative_to(ROOT)),
        "test_accessed": False,
        "validation_used_for_threshold_calibration": True,
        "final_validation_used_for_reporting": True,
    }
    (OUTPUT / "final_model_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (OUTPUT / "feature_schema.json").write_text(
        json.dumps(
            {
                "features": features,
                "prediction_target": "large_deviation_next_week",
                "decision_threshold": float(best_threshold),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    final_predictions.sample(5, random_state=SEED)[
        features
    ].to_csv(OUTPUT / "sample_model_input.csv", index=False) if False else None
    final_eval.sample(5, random_state=SEED)[features].to_csv(
        OUTPUT / "sample_model_input.csv",
        index=False,
    )
    print(comparison.to_string(index=False))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
