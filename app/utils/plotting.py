import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional


def plot_time_series(
    historical_df: Optional[pd.DataFrame],
    predictions_df: pd.DataFrame,
    series_id: str,
    title: str = "Sales Forecast",
) -> go.Figure:
    fig = go.Figure()

    if historical_df is not None:
        series_hist = historical_df[historical_df["series_id"] == series_id]
        if len(series_hist) > 0:
            fig.add_trace(
                go.Scatter(
                    x=series_hist["date"],
                    y=series_hist["sales"],
                    mode="lines",
                    name="Historical Sales",
                    line=dict(color="#1f77b4", width=2),
                )
            )

    series_pred = predictions_df[predictions_df["series_id"] == series_id]
    if len(series_pred) > 0:
        fig.add_trace(
            go.Scatter(
                x=series_pred["date"],
                y=series_pred["prediction"],
                mode="lines+markers",
                name="Prediction",
                line=dict(color="#ff7f0e", width=2, dash="dash"),
                marker=dict(size=4),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
    )

    return fig


def plot_aggregate_sales(
    historical_df: Optional[pd.DataFrame],
    predictions_df: pd.DataFrame,
    title: str = "Aggregate Sales",
) -> go.Figure:
    fig = go.Figure()

    if historical_df is not None:
        agg_hist = (
            historical_df.groupby("date")["sales"]
            .sum()
            .reset_index()
            .sort_values("date")
        )
        fig.add_trace(
            go.Scatter(
                x=agg_hist["date"],
                y=agg_hist["sales"],
                mode="lines",
                name="Historical Sales (All Series)",
                line=dict(color="#1f77b4", width=2),
            )
        )

    agg_pred = (
        predictions_df.groupby("date")["prediction"]
        .sum()
        .reset_index()
        .sort_values("date")
    )
    fig.add_trace(
        go.Scatter(
            x=agg_pred["date"],
            y=agg_pred["prediction"],
            mode="lines+markers",
            name="Predictions (All Series)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
            marker=dict(size=4),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Total Sales",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
    )

    return fig


def plot_multiple_series(
    predictions_df: pd.DataFrame,
    series_ids: list[str],
    title: str = "Multi-Series Comparison",
) -> go.Figure:
    fig = go.Figure()

    colors = px.colors.qualitative.Set1

    for i, series_id in enumerate(series_ids):
        series_data = predictions_df[predictions_df["series_id"] == series_id]
        if len(series_data) > 0:
            fig.add_trace(
                go.Scatter(
                    x=series_data["date"],
                    y=series_data["prediction"],
                    mode="lines",
                    name=series_id,
                    line=dict(color=colors[i % len(colors)], width=2),
                )
            )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Sales Prediction",
        hovermode="x unified",
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        height=500,
    )

    return fig


def plot_forecast_distribution(
    predictions_df: pd.DataFrame, title: str = "Prediction Distribution"
) -> go.Figure:
    fig = go.Figure()

    for series_id in predictions_df["series_id"].unique():
        series_data = predictions_df[predictions_df["series_id"] == series_id]
        fig.add_trace(
            go.Box(
                y=series_data["prediction"],
                name=series_id,
                boxmean=True,
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Series",
        yaxis_title="Prediction Value",
        height=500,
        showlegend=False,
    )

    return fig


def plot_forecast_by_day(
    predictions_df: pd.DataFrame, title: str = "Forecast by Day of Horizon"
) -> go.Figure:
    df = predictions_df.copy()
    df["forecast_day"] = df.groupby("series_id").cumcount() + 1

    daily_stats = (
        df.groupby("forecast_day")["prediction"].agg(["mean", "std"]).reset_index()
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=daily_stats["forecast_day"],
            y=daily_stats["mean"],
            mode="lines+markers",
            name="Mean Prediction",
            error_y=dict(type="data", array=daily_stats["std"]),
            line=dict(color="#1f77b4", width=2),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Forecast Day (1-90)",
        yaxis_title="Prediction Value",
        hovermode="x unified",
        height=500,
    )

    return fig


def plot_feature_importance(
    model,
    feature_names: list[str] | None = None,
    top_n: int = 20,
    title: str = "Feature Importance",
) -> go.Figure:
    importance = model.feature_importance(importance_type="gain")

    model_features = model.feature_name()
    feature_df = pd.DataFrame({"feature": model_features, "importance": importance})
    feature_df = feature_df.sort_values("importance", ascending=False).head(top_n)

    fig = go.Figure(
        data=[
            go.Bar(
                x=feature_df["importance"],
                y=feature_df["feature"],
                orientation="h",
                marker=dict(color="#1f77b4"),
            )
        ]
    )

    fig.update_layout(
        title=title,
        xaxis_title="Importance (Gain)",
        yaxis_title="Feature",
        height=500,
        yaxis=dict(autorange="reversed"),
    )

    return fig


def plot_error_distribution(
    actual: pd.Series, predicted: pd.Series, title: str = "Error Distribution"
) -> go.Figure:
    errors = actual.values - predicted.values

    fig = go.Figure(
        data=[
            go.Histogram(
                x=errors,
                nbinsx=30,
                marker=dict(color="#1f77b4"),
                name="Errors",
            )
        ]
    )

    fig.update_layout(
        title=title,
        xaxis_title="Error (Actual - Predicted)",
        yaxis_title="Frequency",
        height=400,
        showlegend=False,
    )

    return fig


def plot_actual_vs_predicted(
    actual: pd.Series, predicted: pd.Series, title: str = "Actual vs Predicted"
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Predictions",
            marker=dict(color="#1f77b4", size=6, opacity=0.6),
        )
    )

    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())

    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Perfect Prediction",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Actual Values",
        yaxis_title="Predicted Values",
        hovermode="closest",
        height=500,
    )

    return fig


def plot_metrics_comparison(
    metrics: dict[str, float], title: str = "Model Metrics"
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(metrics.keys()),
                y=list(metrics.values()),
                marker=dict(color="#1f77b4"),
            )
        ]
    )

    fig.update_layout(
        title=title,
        xaxis_title="Metric",
        yaxis_title="Value",
        height=400,
        showlegend=False,
    )

    return fig
