import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
from typing import Optional
import pickle
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

from ..data.feature_engineering import (
    add_temporal_features,
    add_lag_features,
    add_rolling_features,
    add_ema_features,
    add_days_since_last_sale,
    add_promotion_features,
    add_holiday_features,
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
    promotions: Optional[pd.DataFrame] = None,
    holidays: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    df = df.copy()
    df = add_temporal_features(df)

    lag_features = [col for col in model.feature_name() if "lag" in col]
    rolling_features = [col for col in model.feature_name() if "rolling" in col]
    ema_features = [col for col in model.feature_name() if "ema" in col]
    promo_features = [col for col in model.feature_name() if "promotion" in col]
    holiday_features = [col for col in model.feature_name() if "holiday" in col]

    if promo_features:
        df = add_promotion_features(df, promotions)

    if holiday_features:
        df = add_holiday_features(df, holidays)

    return df


def generate_future_dates(
    start_date: pd.Timestamp, horizon: int = HORIZON
) -> pd.DatetimeIndex:
    return pd.date_range(start=start_date, periods=horizon, freq="D")


def predict_series(
    model: lgb.LGBMRegressor,
    series_id: str,
    historical_data: pd.DataFrame,
    horizon: int = HORIZON,
    promotions: Optional[pd.DataFrame] = None,
    holidays: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    series_history = historical_data[historical_data["series_id"] == series_id].copy()
    series_history = series_history.sort_values("date")

    last_date = series_history["date"].max()
    future_dates = generate_future_dates(last_date + pd.Timedelta(days=1), horizon)

    feature_cols = model.feature_name()
    predictions = []

    current_data = series_history.copy()

    for future_date in tqdm(future_dates, desc=f"Predicting {series_id}"):
        pred_row = pd.DataFrame(
            {"series_id": [series_id], "date": [future_date], "sales": [np.nan]}
        )

        combined = pd.concat([current_data, pred_row], ignore_index=True)

        lag_values = {}
        for lag in LAG_FEATURES:
            lag_date = future_date - pd.Timedelta(days=lag)
            lag_value = combined[combined["date"] == lag_date]["sales"]
            if len(lag_value) > 0:
                lag_values[f"sales_lag_{lag}"] = lag_value.iloc[0]
            else:
                lag_values[f"sales_lag_{lag}"] = 0

        combined = combined.sort_values(["series_id", "date"])
        for col in lag_values:
            combined.loc[combined["date"] == future_date, col] = lag_values[col]

        for window in ROLLING_WINDOWS:
            window_end = future_date - pd.Timedelta(days=1)
            window_start = window_end - pd.Timedelta(days=window - 1)
            window_data = combined[
                (combined["date"] >= window_start)
                & (combined["date"] <= window_end)
                & (combined["series_id"] == series_id)
            ]["sales"]

            if len(window_data) > 0:
                combined.loc[
                    combined["date"] == future_date, f"sales_rolling_mean_{window}"
                ] = window_data.mean()
                combined.loc[
                    combined["date"] == future_date, f"sales_rolling_std_{window}"
                ] = window_data.std()
                combined.loc[
                    combined["date"] == future_date, f"sales_rolling_min_{window}"
                ] = window_data.min()
                combined.loc[
                    combined["date"] == future_date, f"sales_rolling_max_{window}"
                ] = window_data.max()

        for window in EMA_WINDOWS:
            ema = (
                combined[combined["series_id"] == series_id]["sales"]
                .ewm(span=window, adjust=False)
                .mean()
            )
            if len(ema) > 0:
                combined.loc[combined["date"] == future_date, f"sales_ema_{window}"] = (
                    ema.iloc[-1]
                )

        combined.loc[combined["date"] == future_date, "days_since_last_sale"] = (
            combined[combined["series_id"] == series_id]["sales"]
            .iloc[-(ROLLING_WINDOWS[0] + 1) : -1]
            .apply(lambda x: 0 if x > 0 else None)
            .ffill()
            .iloc[-1]
            if len(combined[combined["series_id"] == series_id]) > 1
            else 0
        )

        if f"sales_growth_{ROLLING_WINDOWS[0]}" in feature_cols:
            for window in ROLLING_WINDOWS:
                lag_date = future_date - pd.Timedelta(days=window)
                lag_value = combined[combined["date"] == lag_date]["sales"]
                current_value = combined[
                    combined["date"] == future_date - pd.Timedelta(days=1)
                ]["sales"]
                if len(lag_value) > 0 and len(current_value) > 0:
                    combined.loc[
                        combined["date"] == future_date, f"sales_growth_{window}"
                    ] = (current_value.iloc[0] - lag_value.iloc[0]) / (
                        lag_value.iloc[0] + 1e-8
                    )

        row_features = prepare_prediction_features(
            combined[combined["date"] == future_date],
            model,
            promotions,
            holidays,
        )

        X_pred = row_features[feature_cols].copy()
        for col in X_pred.columns:
            if X_pred[col].dtype == "object":
                X_pred[col] = X_pred[col].astype("category")

        prediction = model.predict(X_pred)[0]
        predictions.append(
            {
                "series_id": series_id,
                "date": future_date,
                "prediction": max(0, prediction),
            }
        )

        row_features.loc[row_features["date"] == future_date, "sales"] = max(
            0, prediction
        )
        current_data = pd.concat([current_data, row_features], ignore_index=True)

    return pd.DataFrame(predictions)


def predict_batch(
    model: lgb.LGBMRegressor,
    historical_data: pd.DataFrame,
    series_ids: list[str],
    horizon: int = HORIZON,
    promotions: Optional[pd.DataFrame] = None,
    holidays: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    all_predictions = []

    for series_id in tqdm(series_ids, desc="Predicting series"):
        pred_df = predict_series(
            model,
            series_id,
            historical_data,
            horizon,
            promotions,
            holidays,
        )
        all_predictions.append(pred_df)

    return pd.concat(all_predictions, ignore_index=True)


def save_predictions(predictions: pd.DataFrame, path: Path):
    predictions.to_parquet(path, index=False)
    print(f"Predictions saved to {path}")


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
