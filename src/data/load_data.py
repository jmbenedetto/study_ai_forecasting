import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


def load_sales_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_promotions(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_weather(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_holidays(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_product_hierarchy(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df


def load_prices_and_stock(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_all_data(raw_data_dir: Path) -> dict:
    data = {}

    sales_path = raw_data_dir / "sales.parquet"
    if sales_path.exists():
        data["sales"] = load_sales_data(sales_path)
    else:
        print(f"Warning: {sales_path} not found")
        data["sales"] = None

    promotions_path = raw_data_dir / "promotions.parquet"
    if promotions_path.exists():
        data["promotions"] = load_promotions(promotions_path)
    else:
        print(f"Warning: {promotions_path} not found")
        data["promotions"] = None

    weather_path = raw_data_dir / "weather.parquet"
    if weather_path.exists():
        data["weather"] = load_weather(weather_path)
    else:
        print(f"Warning: {weather_path} not found")
        data["weather"] = None

    holidays_path = raw_data_dir / "holidays.parquet"
    if holidays_path.exists():
        data["holidays"] = load_holidays(holidays_path)
    else:
        print(f"Warning: {holidays_path} not found")
        data["holidays"] = None

    hierarchy_path = raw_data_dir / "product_hierarchy.parquet"
    if hierarchy_path.exists():
        data["hierarchy"] = load_product_hierarchy(hierarchy_path)
    else:
        print(f"Warning: {hierarchy_path} not found")
        data["hierarchy"] = None

    prices_path = raw_data_dir / "prices_stock.parquet"
    if prices_path.exists():
        data["prices"] = load_prices_and_stock(prices_path)
    else:
        print(f"Warning: {prices_path} not found")
        data["prices"] = None

    return data


def create_sample_data(n_series: int = 1000, n_days: int = 365) -> pd.DataFrame:
    np.random.seed(42)

    series_ids = [f"series_{i}" for i in range(n_series)]
    dates = pd.date_range(start="2023-01-01", periods=n_days)

    data = []
    for series_id in tqdm(series_ids, desc="Creating sample data"):
        base_demand = np.random.uniform(0.1, 2.0)
        trend = np.random.uniform(-0.001, 0.001)
        seasonality_amp = np.random.uniform(0.1, 0.5)
        noise_level = np.random.uniform(0.1, 0.3)

        for i, date in enumerate(dates):
            seasonal = seasonality_amp * np.sin(2 * np.pi * i / 7)
            noise = np.random.normal(0, noise_level)
            sales = max(0, base_demand + trend * i + seasonal + noise)

            data.append({"series_id": series_id, "date": date, "sales": sales})

    return pd.DataFrame(data)


def save_processed_data(df: pd.DataFrame, name: str, processed_dir: Path):
    output_path = processed_dir / f"{name}.parquet"
    df.to_parquet(output_path, index=False)
    print(f"Saved {name} to {output_path}")


def load_processed_data(name: str, processed_dir: Path) -> pd.DataFrame:
    input_path = processed_dir / f"{name}.parquet"
    return pd.read_parquet(input_path)
