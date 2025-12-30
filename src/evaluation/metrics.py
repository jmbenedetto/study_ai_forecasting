import numpy as np
import pandas as pd
from typing import Optional


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / (denominator + 1e-8)) * 100


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 7,
) -> float:
    naive_error = np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality]))
    mae_val = np.mean(np.abs(y_true - y_pred))
    return mae_val / (naive_error + 1e-8)


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sum(np.abs(y_true - y_pred)) / (np.sum(y_true) + 1e-8) * 100


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: Optional[np.ndarray] = None,
    seasonality: int = 7,
) -> dict:
    metrics = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "wmape": wmape(y_true, y_pred),
    }

    if y_train is not None:
        metrics["mase"] = mase(y_true, y_pred, y_train, seasonality)

    return metrics


def evaluate_by_segment(
    df: pd.DataFrame,
    segment_col: str = "turnover_segment",
) -> pd.DataFrame:
    results = []

    for segment in df[segment_col].unique():
        segment_df = df[df[segment_col] == segment]
        metrics = evaluate_predictions(
            segment_df["actual"].values,
            segment_df["pred"].values,
            segment_df.get("train_sales"),
        )
        metrics["segment"] = segment
        results.append(metrics)

    return pd.DataFrame(results)
