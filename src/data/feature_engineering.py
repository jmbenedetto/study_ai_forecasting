import pandas as pd
import numpy as np
from typing import Optional
import warnings

warnings.filterwarnings("ignore")


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    df["season"] = df["month"] % 12 // 3 + 1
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


def add_days_since_last_sale(
    df: pd.DataFrame, group_col: str = "series_id"
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    df["sold_today"] = (df["sales"] > 0).astype(int)
    df["days_since_last_sale"] = (
        df.groupby(group_col)["sold_today"]
        .apply(lambda x: x.cumsum().where(x == 0).ffill() + 1)
        .fillna(0)
        .values
    )
    df = df.drop(columns=["sold_today"])

    return df


def add_promotion_features(
    df: pd.DataFrame, promotions: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    df = df.copy()
    df["promotion_active"] = 0
    df["days_since_promotion"] = -1
    df["days_until_promotion"] = -1

    if promotions is not None:
        df = df.merge(
            promotions[["date", "series_id", "promo_type"]].rename(
                columns={"promo_type": "promotion_active"}
            ),
            on=["date", "series_id"],
            how="left",
        )
        df["promotion_active"] = df["promotion_active"].fillna(0)

    return df


def add_holiday_features(
    df: pd.DataFrame, holidays: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    df = df.copy()
    df["is_holiday"] = 0
    df["pre_holiday"] = 0
    df["post_holiday"] = 0

    if holidays is not None:
        holiday_dates = set(holidays["date"].dt.date)
        df["is_holiday"] = df["date"].dt.date.isin(holiday_dates).astype(int)
        df["pre_holiday"] = (
            (df["date"] - pd.Timedelta(days=2)).dt.date.isin(holiday_dates)
            | (df["date"] - pd.Timedelta(days=1)).dt.date.isin(holiday_dates)
        ).astype(int)
        df["post_holiday"] = (
            (df["date"] + pd.Timedelta(days=1)).dt.date.isin(holiday_dates)
            | (df["date"] + pd.Timedelta(days=2)).dt.date.isin(holiday_dates)
        ).astype(int)

    return df


def segment_products(
    df: pd.DataFrame,
    high_threshold: float = 0.5,
    med_threshold: float = 0.1,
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
    lags: list[int] = [7, 14, 21, 28, 56],
    rolling_windows: list[int] = [7, 14, 28],
    ema_windows: list[int] = [7, 14, 28],
    add_promo: bool = False,
    promotions: Optional[pd.DataFrame] = None,
    add_holidays: bool = False,
    holidays: Optional[pd.DataFrame] = None,
    segment: bool = False,
) -> pd.DataFrame:
    df = add_temporal_features(df)
    df = add_lag_features(df, lags)
    df = add_rolling_features(df, rolling_windows)
    df = add_growth_features(df, rolling_windows)
    df = add_ema_features(df, ema_windows)
    df = add_days_since_last_sale(df)

    if add_promo:
        df = add_promotion_features(df, promotions)

    if add_holidays:
        df = add_holiday_features(df, holidays)

    if segment:
        df = segment_products(df)

    df = df.dropna(subset=["sales"])

    return df
