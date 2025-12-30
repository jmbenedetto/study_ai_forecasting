import pandas as pd
import pickle
import warnings
import sys
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")


def load_predictions(predictions_path: Path) -> pd.DataFrame:
    if predictions_path.exists():
        predictions = pd.read_parquet(predictions_path)
        predictions["date"] = pd.to_datetime(predictions["date"])
        return predictions
    return None


def load_model(model_path: Path):
    if model_path.exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None


def get_historical_data(
    predictions_path: Path, n_series: int = 100, n_days: int = 365
) -> pd.DataFrame:
    try:
        sys.path.append(str(predictions_path.parent.parent.parent))
        from src.data.load_data import create_sample_data
        from src.data.feature_engineering import prepare_features
        from src.utils.config import (
            LAG_FEATURES,
            ROLLING_WINDOWS,
            EMA_WINDOWS,
        )

        historical_data = create_sample_data(n_series=n_series, n_days=n_days)
        historical_data = prepare_features(
            historical_data,
            lags=LAG_FEATURES,
            rolling_windows=ROLLING_WINDOWS,
            ema_windows=EMA_WINDOWS,
            segment=True,
        )
        return historical_data
    except Exception as e:
        print(f"Warning: Could not load historical data: {e}")
        return None


def load_historical_sales(sales_path: Path) -> pd.DataFrame:
    if sales_path.exists():
        sales_data = pd.read_parquet(sales_path)
        sales_data["date"] = pd.to_datetime(sales_data["date"])
        return sales_data
    return None


def load_data_for_app(
    predictions_path: Path,
    model_path: Path,
    historical_data_path: Optional[Path] = None,
    historical_sales_path: Optional[Path] = None,
) -> dict:
    predictions = load_predictions(predictions_path)
    model = load_model(model_path)
    historical_data = None
    historical_sales = None

    if historical_data_path and historical_data_path.exists():
        historical_data = pd.read_parquet(historical_data_path)
        historical_data["date"] = pd.to_datetime(historical_data["date"])

    if historical_sales_path and historical_sales_path.exists():
        historical_sales = load_historical_sales(historical_sales_path)

    return {
        "predictions": predictions,
        "model": model,
        "historical_data": historical_data,
        "historical_sales": historical_sales,
    }
