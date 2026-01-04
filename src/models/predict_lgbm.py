import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
from typing import Optional
import pickle
from tqdm import tqdm
import warnings
from dateutil.relativedelta import relativedelta

warnings.filterwarnings("ignore")

from ..data.feature_engineering import (
    add_temporal_features,
    add_lag_features,
    add_rolling_features,
    add_ema_features,
    add_months_since_last_order,
)
from ..utils.config import (
    LAG_FEATURES,
    ROLLING_WINDOWS,
    EMA_WINDOWS,
    HORIZON,
)


def prepare_prediction_features(
    df: pd.DataFrame,
    model: lgb.LGBMRegressor,
) -> pd.DataFrame:
    df = df.copy()
    df = add_temporal_features(df)

    # The model already has the feature names, we'll use them for prediction
    return df


def generate_future_dates(
    start_date: pd.Timestamp, horizon: int = HORIZON
) -> pd.DatetimeIndex:
    return pd.date_range(start=start_date, periods=horizon, freq="M")


def predict_series(
    model: lgb.LGBMRegressor,
    series_id: str,
    historical_data: pd.DataFrame,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """
    Predict future months for a single product series.
    For monthly forecasting, we generate all features at once rather than recursively.
    """
    series_history = historical_data[historical_data["series_id"] == series_id].copy()
    series_history = series_history.sort_values("date")

    last_date = series_history["date"].max()
    future_dates = generate_future_dates(last_date + relativedelta(months=1), horizon)

    # Create future data structure
    future_data = []
    for future_date in future_dates:
        row = {"series_id": series_id, "date": future_date, "sales": np.nan}

        # Copy hierarchy columns if they exist
        for col in ["L1", "L2", "L3", "initial_inventory", "final_inventory"]:
            if col in series_history.columns:
                last_value = series_history[col].iloc[-1]
                row[col] = last_value

        future_data.append(row)

    future_df = pd.DataFrame(future_data)
    combined_data = pd.concat([series_history, future_df], ignore_index=True)
    combined_data = combined_data.sort_values(["date"])

    # Apply feature engineering to combined data
    # For prediction, we need to handle NaN sales values in future months
    from ..data.feature_engineering import prepare_features

    # Temporarily fill NaN sales with 0 for feature engineering
    combined_data_for_features = combined_data.copy()
    combined_data_for_features["sales"] = combined_data_for_features["sales"].fillna(0)
    combined_data_for_features = prepare_features(
        combined_data_for_features, segment=False
    )

    # Restore NaN for sales in future periods
    combined_data_for_features.loc[combined_data["sales"].isna(), "sales"] = np.nan
    combined_data = combined_data_for_features

    # Extract future rows for prediction
    future_predictions = combined_data[combined_data["date"].isin(future_dates)].copy()

    # Use the same feature columns as used during training
    feature_cols = model.feature_name()
    # Filter to only columns that exist in our data
    feature_cols = [col for col in feature_cols if col in future_predictions.columns]

    X_pred = future_predictions[feature_cols].copy()

    # Handle categorical features
    categorical_cols = X_pred.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        X_pred[col] = X_pred[col].astype("category")

    # Make predictions
    predictions = model.predict(X_pred)

    # Create results dataframe
    results = []
    for i, future_date in enumerate(future_dates):
        results.append(
            {
                "series_id": series_id,
                "date": future_date,
                "prediction": max(0, predictions[i]),
            }
        )

    return pd.DataFrame(results)


def predict_batch(
    model: lgb.LGBMRegressor,
    historical_data: pd.DataFrame,
    series_ids: list[str],
    horizon: int = HORIZON,
) -> pd.DataFrame:
    all_predictions = []

    for series_id in tqdm(series_ids, desc="Predicting series"):
        pred_df = predict_series(
            model,
            series_id,
            historical_data,
            horizon,
        )
        all_predictions.append(pred_df)

    return pd.concat(all_predictions, ignore_index=True)


def save_predictions(predictions: pd.DataFrame, path: Path):
    predictions.to_parquet(path, index=False)
    print(f"Predictions saved to {path}")


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
