"""CashFlowAI spare dashboard: next-week cash-flow anomaly risk."""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spare_data import (
    load_dashboard_sample,
    load_feature_importance,
    load_feature_schema,
    load_final_predictions,
    load_model_comparison,
    load_summary,
    load_threshold_calibration,
    package_root,
)


st.set_page_config(
    page_title="CashFlowAI Spare — Anomaly Risk",
    page_icon="CF",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.4rem;}
    .hero {padding: 1.1rem 1.3rem; border-radius: 12px;
           background: linear-gradient(120deg,#123c53,#217a8c); color:white;}
    .risk-high {padding:.55rem .8rem;border-left:5px solid #bb3e3e;background:#fff1f1}
    .risk-medium {padding:.55rem .8rem;border-left:5px solid #c58a21;background:#fff8e7}
    .risk-low {padding:.55rem .8rem;border-left:5px solid #277a55;background:#edf8f2}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def summary() -> dict:
    return load_summary()


@st.cache_data(show_spinner=False)
def dashboard_data() -> pd.DataFrame:
    return load_dashboard_sample()


@st.cache_data(show_spinner=False)
def comparison() -> pd.DataFrame:
    return load_model_comparison()


@st.cache_data(show_spinner=False)
def threshold_data() -> pd.DataFrame:
    return load_threshold_calibration()


@st.cache_data(show_spinner=False)
def importance() -> pd.DataFrame:
    return load_feature_importance()


@st.cache_resource(show_spinner=False)
def model() -> lgb.Booster:
    return lgb.Booster(
        model_file=str(package_root() / "02_Model/lgbm_anomaly.txt")
    )


def _risk_label(probability: float, threshold: float) -> str:
    if probability >= min(0.8, threshold + 0.2):
        return "High"
    if probability >= threshold:
        return "Elevated"
    return "Normal"


def _sidebar() -> str:
    st.sidebar.markdown("## CashFlowAI")
    st.sidebar.caption("SPARE PROBLEM — anomaly risk")
    pages = (
        "Overview",
        "Risk Queue",
        "Customer Explorer",
        "Model Performance",
        "Batch Scoring",
        "Methodology",
    )
    page = st.sidebar.radio("Navigate", pages)
    st.sidebar.markdown("---")
    st.sidebar.warning(
        "Synthetic-data academic prototype. Not financial advice, credit "
        "scoring, overdraft detection or a balance forecast."
    )
    st.sidebar.caption(
        "This is the spare alternative to the primary next-week cash-flow "
        "forecasting project."
    )
    return page


def overview() -> None:
    s = summary()
    metrics = s["final_metrics"]
    data = dashboard_data()
    threshold = float(s["selected_threshold"])
    st.markdown(
        "<div class='hero'><h1>Cash-flow anomaly risk</h1>"
        "<p>Predict whether a customer's next-week net bank-transaction cash "
        "flow will move outside the recent normal range.</p></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(5)
    cols[0].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    cols[1].metric("PR-AUC", f"{metrics['average_precision']:.3f}")
    cols[2].metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.3f}")
    cols[3].metric("F1 at selected threshold", f"{metrics['f1']:.3f}")
    cols[4].metric("Anomaly rate", f"{metrics['positive_rate']:.2%}")
    st.caption(
        f"Selected LightGBM threshold: {threshold:.4f}. "
        f"Evaluation rows: {metrics['rows']:,}."
    )
    left, right = st.columns([1.3, 1])
    with left:
        comp = comparison().sort_values("average_precision")
        st.plotly_chart(
            px.bar(
                comp,
                x="average_precision",
                y="model",
                orientation="h",
                labels={"average_precision": "PR-AUC", "model": "Model"},
                title="Non-deep-learning model comparison",
                color="average_precision",
                color_continuous_scale="Blues",
            ),
            width="stretch",
        )
    with right:
        counts = data["predicted_anomaly"].map({0: "Normal", 1: "Anomaly"}).value_counts()
        st.plotly_chart(
            px.pie(
                values=counts.values,
                names=counts.index,
                title="Alert distribution in dashboard sample",
                color=counts.index,
                color_discrete_map={"Normal": "#2b718d", "Anomaly": "#c05a4b"},
            ),
            width="stretch",
        )
    st.info(
        "The event is two-sided: an unusually large positive or negative "
        "cash-flow movement is classified as an anomaly."
    )


def risk_queue() -> None:
    s = summary()
    data = dashboard_data().copy()
    st.title("Risk Queue")
    threshold = st.slider(
        "Alert probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(s["selected_threshold"]),
        step=0.01,
    )
    data["risk"] = np.where(
        data["probability"] >= threshold,
        "Elevated",
        "Normal",
    )
    filtered = data.loc[data["probability"] >= threshold].sort_values(
        "probability", ascending=False
    )
    cols = st.columns(3)
    cols[0].metric("Customers in queue", f"{filtered['pseudonym'].nunique():,}")
    cols[1].metric("Rows above threshold", f"{len(filtered):,}")
    cols[2].metric(
        "Precision in dashboard sample",
        f"{filtered['actual_anomaly'].mean():.3f}" if len(filtered) else "n/a",
    )
    display = filtered[
        [
            "pseudonym",
            "target_week_start",
            "target_net_eur",
            "lower_bound",
            "upper_bound",
            "probability",
            "actual_anomaly",
            "stratum",
        ]
    ].head(500)
    st.dataframe(
        display.rename(
            columns={
                "pseudonym": "Customer",
                "target_week_start": "Target week",
                "target_net_eur": "Actual net flow (EUR)",
                "lower_bound": "Recent lower bound (EUR)",
                "upper_bound": "Recent upper bound (EUR)",
                "probability": "Anomaly probability",
                "actual_anomaly": "Actual anomaly",
                "stratum": "Population stratum",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download alert queue",
        data.loc[data["probability"] >= threshold]
        .sort_values("probability", ascending=False)
        .to_csv(index=False)
        .encode("utf-8"),
        file_name="cashflowai_anomaly_alerts.csv",
        mime="text/csv",
    )


def customer_explorer() -> None:
    data = dashboard_data()
    st.title("Customer Explorer")
    customer = st.selectbox("Customer", sorted(data["pseudonym"].unique()))
    rows = data.loc[data["pseudonym"] == customer].sort_values(
        "origin_week_index"
    )
    origin = st.select_slider(
        "Forecast origin",
        options=rows["origin_week_index"].tolist(),
        value=rows["origin_week_index"].max(),
        format_func=lambda value: (
            f"Week {value}: "
            f"{rows.loc[rows['origin_week_index'] == value, 'target_week_start'].iloc[0]}"
        ),
    )
    row = rows.loc[rows["origin_week_index"] == origin].iloc[0]
    label = _risk_label(float(row["probability"]), float(summary()["selected_threshold"]))
    st.markdown(
        f"<div class='risk-{label.lower()}'><strong>{label} risk</strong> — "
        f"anomaly probability {row['probability']:.2%}</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    cols[0].metric("Actual target net flow", f"{row['target_net_eur']:,.2f} EUR")
    cols[1].metric("Recent median", f"{row['rolling_4_median_eur']:,.2f} EUR")
    cols[2].metric("Recent IQR", f"{row['rolling_8_iqr_eur']:,.2f} EUR")
    cols[3].metric("Actual anomaly", "Yes" if row["actual_anomaly"] else "No")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rows["origin_week_index"],
            y=rows["probability"],
            mode="lines+markers",
            name="Anomaly probability",
            line={"color": "#174f68", "width": 3},
        )
    )
    fig.add_hline(
        y=float(summary()["selected_threshold"]),
        line_dash="dash",
        line_color="#bb3e3e",
        annotation_text="Alert threshold",
    )
    fig.add_vline(x=origin, line_dash="dot", annotation_text="Selected origin")
    fig.update_layout(
        title="Anomaly risk across customer-week origins",
        xaxis_title="Origin week index",
        yaxis_title="Probability",
        yaxis_range=[0, 1],
    )
    st.plotly_chart(fig, width="stretch")
    band = pd.DataFrame(
        {
            "week": rows["target_week_start"].astype(str),
            "actual": rows["target_net_eur"],
            "normal_lower": rows["lower_bound"],
            "normal_upper": rows["upper_bound"],
        }
    )
    st.plotly_chart(
        px.line(
            band,
            x="week",
            y=["actual", "normal_lower", "normal_upper"],
            labels={"value": "EUR", "week": "Target week", "variable": "Series"},
            title="Actual cash flow versus recent normal band",
        ),
        width="stretch",
    )
    st.caption(
        "The band is the four-week median plus/minus the eight-week IQR. "
        "Both are past-only at the forecast origin."
    )


def performance() -> None:
    s = summary()
    metrics = s["final_metrics"]
    st.title("Model Performance")
    cols = st.columns(5)
    cols[0].metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    cols[1].metric("PR-AUC", f"{metrics['average_precision']:.4f}")
    cols[2].metric("Brier score", f"{metrics['brier_score']:.4f}")
    cols[3].metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.4f}")
    cols[4].metric("F1", f"{metrics['f1']:.4f}")
    threshold = threshold_data()
    st.plotly_chart(
        px.line(
            threshold.sort_values("threshold"),
            x="threshold",
            y=["precision", "recall", "f1", "balanced_accuracy"],
            labels={"value": "Metric", "variable": "Metric"},
            title="Threshold calibration on training-only validation",
        ),
        width="stretch",
    )
    top = importance().sort_values("gain", ascending=True).tail(20)
    st.plotly_chart(
        px.bar(
            top,
            x="gain",
            y="feature",
            orientation="h",
            title="LightGBM feature importance by gain",
            labels={"gain": "Gain", "feature": "Feature"},
        ),
        width="stretch",
    )
    st.caption(
        "Feature importance is descriptive and does not establish causality. "
        "The final evaluation period is separated from threshold calibration."
    )


def batch_scoring() -> None:
    schema = load_feature_schema()
    features = schema["features"]
    st.title("Batch Scoring")
    st.info(
        "Upload a CSV containing the 64 past-only model features. Use synthetic "
        "or anonymised data only. This page does not accept raw bank records."
    )
    upload = st.file_uploader("Model-ready feature CSV", type=["csv"])
    if upload is None:
        sample = pd.read_csv(
            package_root() / "02_Model/sample_model_input.csv"
        )
        st.caption("Example model-ready input")
        st.dataframe(sample.head(3), width="stretch", hide_index=True)
        return
    frame = pd.read_csv(upload)
    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        st.error(f"Missing {len(missing)} required feature columns.")
        st.code("\n".join(missing[:20]))
        return
    matrix = frame[features].apply(pd.to_numeric, errors="coerce")
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        st.error("Feature values must be finite numeric values.")
        return
    probability = model().predict(matrix)
    threshold = float(schema["decision_threshold"])
    output = frame.copy()
    output["anomaly_probability"] = probability
    output["predicted_anomaly"] = (
        probability >= threshold
    ).astype(int)
    output["alert"] = np.where(
        probability >= threshold,
        "Elevated",
        "Normal",
    )
    cols = st.columns(3)
    cols[0].metric("Rows scored", f"{len(output):,}")
    cols[1].metric("Elevated alerts", f"{int(output['predicted_anomaly'].sum()):,}")
    cols[2].metric("Threshold", f"{threshold:.4f}")
    st.dataframe(output, width="stretch", hide_index=True)
    st.download_button(
        "Download scores",
        output.to_csv(index=False).encode("utf-8"),
        file_name="cashflowai_anomaly_scores.csv",
        mime="text/csv",
    )


def methodology() -> None:
    st.title("Methodology and Limitations")
    st.markdown(
        """
### Spare problem

Predict whether a customer's next-week net bank-transaction cash flow moves
outside the recent normal range:

`abs(target_net_eur - rolling_4_median_eur) > rolling_8_iqr_eur`

### Why this problem

The original project attempted exact next-week EUR forecasting. This spare
problem instead predicts a materially unusual week, which is more suitable for
early-warning and alert workflows.

### Models

LightGBM and XGBoost, CatBoost, HistGradientBoosting and logistic regression
are compared. The deployment model is the selected non-deep-learning model.

### Evaluation

The data are split chronologically and by customer where applicable. Thresholds
are calibrated on a training-only validation subperiod and reported on a later
validation subperiod.

### Responsible use

The dataset is synthetic. An anomaly is not necessarily financial distress.
This prototype does not determine account balance, overdraft, creditworthiness
or eligibility for financial products.
"""
    )


def main() -> None:
    page = _sidebar()
    if page == "Overview":
        overview()
    elif page == "Risk Queue":
        risk_queue()
    elif page == "Customer Explorer":
        customer_explorer()
    elif page == "Model Performance":
        performance()
    elif page == "Batch Scoring":
        batch_scoring()
    else:
        methodology()


if __name__ == "__main__":
    main()
