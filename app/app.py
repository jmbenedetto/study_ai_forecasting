import streamlit as st
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from utils.data_loader import load_data_for_app, get_historical_data
from utils.plotting import (
    plot_aggregate_sales,
    plot_forecast_distribution,
    plot_forecast_by_day,
    plot_feature_importance,
    plot_metrics_comparison,
)

from src.utils.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    HORIZON,
    LAG_FEATURES,
    ROLLING_WINDOWS,
    EMA_WINDOWS,
)
from src.evaluation.metrics import evaluate_predictions

st.set_page_config(
    page_title="Product Demand Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_app_data():
    predictions_path = PROCESSED_DATA_DIR / "predictions.parquet"
    model_path = MODELS_DIR / "lgbm_model.pkl"
    historical_sales_path = PROCESSED_DATA_DIR / "historical_sales.parquet"

    data = load_data_for_app(
        predictions_path, model_path, historical_sales_path=historical_sales_path
    )

    if data["predictions"] is None:
        st.error("No predictions found. Run main.py first.")
        return None

    if data["model"] is None:
        st.warning("No model found. Some features may be unavailable.")

    return data


def overview_page(data):
    st.title("📊 Product Demand Forecasting Dashboard - Overview")

    predictions = data["predictions"]
    model = data["model"]
    historical_sales = data.get("historical_sales")

    col1, col2, col3, col4 = st.columns(4)

    n_series = predictions["series_id"].nunique()
    n_predictions = len(predictions)
    date_range = f"{predictions['date'].min().strftime('%Y-%m-%d')} to {predictions['date'].max().strftime('%Y-%m-%d')}"

    col1.metric("Number of Series", n_series)
    col2.metric("Forecast Horizon", f"{HORIZON} days")
    col3.metric("Total Predictions", f"{n_predictions:,}")
    col4.metric("Date Range", date_range)

    st.divider()

    if historical_sales is not None:
        st.subheader("Aggregate Sales: Historical vs Forecast")
        fig = plot_aggregate_sales(historical_sales, predictions)
        st.plotly_chart(fig, width="stretch")

        st.subheader("Historical Sales Summary")
        total_sales = historical_sales["sales"].sum()
        avg_sales = historical_sales["sales"].mean()
        st.write(f"Total Historical Sales: {total_sales:,.2f}")
        st.write(f"Average Daily Sales: {avg_sales:,.2f}")
    else:
        st.subheader("Forecast Summary")
        fig = plot_forecast_by_day(predictions)
        st.plotly_chart(fig, width="stretch")

    st.divider()

    if model is not None and hasattr(model, "feature_importance"):
        st.subheader("Feature Importance")
        fig = plot_feature_importance(model, top_n=15)
        st.plotly_chart(fig, width="stretch")


def series_explorer_page(data):
    st.title("🔍 Product Explorer")

    predictions = data["predictions"]
    historical_sales = data.get("historical_sales")

    series_ids = sorted(predictions["series_id"].unique().tolist())

    col1, col2 = st.columns([1, 3])

    with col1:
        selected_series = st.selectbox("Select Series", series_ids, index=0)

        if historical_sales is not None:
            available_series = historical_sales["series_id"].unique().tolist()
            if selected_series in available_series:
                st.info("Historical sales data available")
            else:
                st.warning("No historical sales data for this series")

    with col2:
        st.subheader(f"Forecast for {selected_series}")

        from utils.plotting import plot_time_series

        fig = plot_time_series(historical_sales, predictions, selected_series)
        st.plotly_chart(fig, width="stretch")

        st.subheader("Prediction Data")
        series_data = predictions[predictions["series_id"] == selected_series].copy()
        series_data["forecast_day"] = range(1, len(series_data) + 1)
        st.dataframe(series_data, width="stretch")


def comparison_page(data):
    st.title("📈 Multiple Product Comparison")

    predictions = data["predictions"]

    series_ids = sorted(predictions["series_id"].unique().tolist())

    col1, col2 = st.columns([1, 3])

    with col1:
        st.subheader("Select Series to Compare")
        selected_series = st.multiselect(
            "Choose up to 5 series",
            series_ids,
            default=series_ids[:3] if len(series_ids) >= 3 else series_ids,
            max_selections=5,
        )

    with col2:
        if selected_series:
            from utils.plotting import plot_multiple_series

            fig = plot_multiple_series(predictions, selected_series)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Select series to compare")

    if selected_series:
        st.subheader("Comparison Statistics")
        comparison_stats = []

        for series_id in selected_series:
            series_data = predictions[predictions["series_id"] == series_id]
            stats = {
                "Series": series_id,
                "Mean Prediction": series_data["prediction"].mean(),
                "Std Prediction": series_data["prediction"].std(),
                "Min Prediction": series_data["prediction"].min(),
                "Max Prediction": series_data["prediction"].max(),
            }
            comparison_stats.append(stats)

        stats_df = pd.DataFrame(comparison_stats)
        st.dataframe(stats_df, width="stretch")


def forecast_analysis_page(data):
    st.title("🔮 Demand Forecast Analysis")

    predictions = data["predictions"]
    historical_sales = data.get("historical_sales")

    n_series = predictions["series_id"].nunique()

    if n_series > 1:
        st.subheader("Forecast by Day of Horizon")
        fig = plot_forecast_by_day(predictions)
        st.plotly_chart(fig, width="stretch")

        st.divider()

        st.subheader("Prediction Distribution by Series")
        if n_series <= 10:
            from utils.plotting import plot_forecast_distribution

            fig = plot_forecast_distribution(predictions)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(
                "Too many series to display. Filter to fewer series or use Series Explorer."
            )

        st.divider()

        st.subheader("Daily Forecast Statistics")
        df = predictions.copy()
        df["forecast_day"] = df.groupby("series_id").cumcount() + 1
        daily_stats = (
            df.groupby("forecast_day")["prediction"]
            .agg(["count", "mean", "std", "min", "max"])
            .reset_index()
        )
        daily_stats.columns = ["Forecast Day", "Count", "Mean", "Std", "Min", "Max"]
        st.dataframe(daily_stats, width="stretch")
    else:
        series_id = predictions["series_id"].iloc[0]
        st.subheader(f"Forecast Analysis for {series_id}")

        st.write(
            f"This dashboard shows predictions for a single series over {HORIZON} days."
        )

        st.subheader("Forecast Trend")
        df = predictions.copy()
        df["forecast_day"] = range(1, len(df) + 1)

        from utils.plotting import plot_multiple_series

        fig = plot_multiple_series(predictions, [series_id])
        fig.update_layout(title=f"{series_id} - {HORIZON} Day Forecast")
        st.plotly_chart(fig, width="stretch")

        st.divider()

        st.subheader("Forecast Statistics")
        st.write(f"Total forecasted sales: {df['prediction'].sum():,.2f}")
        st.write(f"Average daily forecast: {df['prediction'].mean():,.2f}")
        st.write(
            f"Forecast range: {df['prediction'].min():,.2f} to {df['prediction'].max():,.2f}"
        )

        st.dataframe(df[["date", "prediction", "forecast_day"]], width="stretch")


def metrics_page(data):
    st.title("📋 Model Performance Metrics")

    model = data["model"]
    historical_data = data["historical_data"]

    if historical_data is None or model is None:
        st.warning(
            "Historical data and model required for metrics calculation. "
            "Run main.py with data saving enabled."
        )
        return

    predictions = data["predictions"]

    col1, col2 = st.columns([1, 3])

    with col1:
        st.subheader("Calculate Metrics")
        selected_series = st.selectbox(
            "Select Series for Validation",
            sorted(historical_data["series_id"].unique().tolist()),
            index=0,
        )
        test_split = st.slider("Test Set Size (%)", 10, 30, 20)

    with col2:
        from src.models.train_lgbm import prepare_for_training

        series_data = historical_data[
            historical_data["series_id"] == selected_series
        ].copy()
        X, y, _, _, _, _, feature_cols = prepare_for_training(series_data)

        test_size = int(len(X) * test_split / 100)
        X_test = X.iloc[-test_size:]
        y_test = y[-test_size:]

        y_pred = model.predict(X_test)

        metrics = evaluate_predictions(y_test, y_pred, y_train=y)

        st.subheader("Model Performance Metrics")
        metrics_display = {k: float(v) for k, v in metrics.items()}
        fig = plot_metrics_comparison(metrics_display)
        st.plotly_chart(fig, width="stretch")

        metrics_df = pd.DataFrame(
            [
                {"Metric": k, "Value": float(v)}
                for k, v in metrics_display.items()
                if not k.startswith("train_")
            ]
        )
        st.dataframe(metrics_df, width="stretch")

        st.divider()

        col3, col4 = st.columns(2)
        with col3:
            from utils.plotting import plot_actual_vs_predicted

            fig = plot_actual_vs_predicted(y_test, y_pred)
            st.plotly_chart(fig, width="stretch")

        with col4:
            from utils.plotting import plot_error_distribution

            fig = plot_error_distribution(y_test, y_pred)
            st.plotly_chart(fig, width="stretch")


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Overview", "Series Explorer", "Comparison", "Forecast Analysis", "Metrics"],
    )

    st.sidebar.divider()

    data = load_app_data()

    if data is None:
        st.stop()

    if page == "Overview":
        overview_page(data)
    elif page == "Series Explorer":
        series_explorer_page(data)
    elif page == "Comparison":
        comparison_page(data)
    elif page == "Forecast Analysis":
        forecast_analysis_page(data)
    elif page == "Metrics":
        metrics_page(data)


if __name__ == "__main__":
    main()
