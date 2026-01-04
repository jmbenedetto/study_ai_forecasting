import pandas as pd
import numpy as np
from typing import Optional
import warnings

warnings.filterwarnings("ignore")


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["season"] = df["month"] % 12 // 3 + 1  # 1=Winter, 2=Spring, 3=Summer, 4=Fall
    return df


def add_lag_features(
    df: pd.DataFrame, lags: list[int], group_col: str = "series_id"
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    for lag in lags:
        df[f"sales_lag_{lag}"] = df.groupby(group_col)["sales"].shift(lag)

    return df


def add_rolling_features(
    df: pd.DataFrame, windows: list[int], group_col: str = "series_id"
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    for window in windows:
        rolling = df.groupby(group_col)["sales"].rolling(window=window)
        df[f"sales_rolling_mean_{window}"] = rolling.mean().reset_index(
            level=0, drop=True
        )
        df[f"sales_rolling_std_{window}"] = rolling.std().reset_index(
            level=0, drop=True
        )
        df[f"sales_rolling_min_{window}"] = rolling.min().reset_index(
            level=0, drop=True
        )
        df[f"sales_rolling_max_{window}"] = rolling.max().reset_index(
            level=0, drop=True
        )

    return df


def add_growth_features(
    df: pd.DataFrame, windows: list[int], group_col: str = "series_id"
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    for window in windows:
        shifted = df.groupby(group_col)["sales"].shift(window)
        df[f"sales_growth_{window}"] = (df["sales"] - shifted) / (shifted + 1e-8)

    return df


def add_ema_features(
    df: pd.DataFrame, windows: list[int], group_col: str = "series_id"
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    for window in windows:
        ema = df.groupby(group_col)["sales"].ewm(span=window).mean()
        df[f"sales_ema_{window}"] = ema.reset_index(level=0, drop=True)

    return df


def add_months_since_last_order(
    df: pd.DataFrame, group_col: str = "series_id"
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    df["ordered_this_month"] = (df["sales"] > 0).astype(int)
    df["months_since_last_order"] = (
        df.groupby(group_col)["ordered_this_month"]
        .apply(lambda x: x.cumsum().where(x == 0).ffill() + 1)
        .fillna(0)
        .values
    )
    df = df.drop(columns=["ordered_this_month"])

    return df


def add_inventory_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add inventory-related features for wholesaler forecasting"""
    df = df.copy()

    # Calculate inventory metrics (assuming inventory columns exist)
    if "initial_inventory" in df.columns:
        df["inventory_turnover"] = df["sales"] / (df["initial_inventory"] + 1e-8)
        df["stockout_flag"] = (df["initial_inventory"] == 0).astype(int)
        df["low_stock_flag"] = (df["initial_inventory"] < df["sales"] * 0.1).astype(int)

    if "final_inventory" in df.columns:
        df["inventory_change"] = df["final_inventory"] - df["initial_inventory"]

    return df


def add_hierarchy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add product hierarchy features"""
    df = df.copy()

    # One-hot encode hierarchy levels (will be handled by LightGBM categorical features)
    # The actual encoding happens during training with categorical_feature parameter

    return df


def segment_products(
    df: pd.DataFrame,
    high_threshold: float = 50,  # Monthly units
    med_threshold: float = 10,  # Monthly units
    high_volatility: float = 1.0,
) -> pd.DataFrame:
    stats = (
        df.groupby("series_id")["sales"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "mean_sales", "std": "std_sales"})
    )
    stats["cv"] = stats["std_sales"] / (stats["mean_sales"] + 1e-8)
    stats["turnover_segment"] = np.where(
        stats["mean_sales"] >= high_threshold,
        "high",
        np.where(stats["mean_sales"] >= med_threshold, "medium", "low"),
    )
    stats["volatility_segment"] = np.where(
        stats["cv"] >= high_volatility, "high", "low"
    )
    df = df.merge(
        stats[["series_id", "turnover_segment", "volatility_segment"]], on="series_id"
    )

    return df


def prepare_features(
    df: pd.DataFrame,
    lags: list[int] = [1, 2, 3, 6, 12],
    rolling_windows: list[int] = [3, 6, 12],
    ema_windows: list[int] = [3, 6, 12],
    segment: bool = False,
) -> pd.DataFrame:
    df = add_temporal_features(df)
    df = add_lag_features(df, lags)
    df = add_rolling_features(df, rolling_windows)
    df = add_growth_features(df, rolling_windows)
    df = add_ema_features(df, ema_windows)
    df = add_months_since_last_order(df)
    df = add_inventory_features(df)
    df = add_hierarchy_features(df)

    if segment:
        df = segment_products(df)

    df = df.dropna(subset=["sales"])

    return df
