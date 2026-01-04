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


def load_inventory(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_product_hierarchy(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df


def load_all_data(raw_data_dir: Path) -> dict:
    data = {}

    sales_path = raw_data_dir / "sales.parquet"
    if sales_path.exists():
        data["sales"] = load_sales_data(sales_path)
    else:
        print(f"Warning: {sales_path} not found")
        data["sales"] = None

    inventory_path = raw_data_dir / "inventory.parquet"
    if inventory_path.exists():
        data["inventory"] = load_inventory(inventory_path)
    else:
        print(f"Warning: {inventory_path} not found")
        data["inventory"] = None

    hierarchy_path = raw_data_dir / "product_hierarchy.parquet"
    if hierarchy_path.exists():
        data["hierarchy"] = load_product_hierarchy(hierarchy_path)
    else:
        print(f"Warning: {hierarchy_path} not found")
        data["hierarchy"] = None

    return data


def create_sample_data(
    n_products: int = 100, n_months: int = 36, n_clients: int = 50
) -> pd.DataFrame:
    """
    Create sample wholesaler data with client-level inventory and sales.
    Returns company-level aggregated data for forecasting.
    """
    np.random.seed(42)

    # Generate product hierarchy
    l1_categories = [
        "Electronics",
        "Home & Garden",
        "Clothing",
        "Food & Beverage",
        "Health & Beauty",
    ]
    l2_categories = [
        "Smartphones",
        "Laptops",
        "TVs",
        "Tools",
        "Furniture",
        "Shoes",
        "Accessories",
        "Snacks",
        "Beverages",
        "Personal Care",
    ]
    l3_categories = ["Premium", "Standard", "Budget", "Eco-Friendly", "Luxury"]

    products = []
    for i in range(n_products):
        l1 = np.random.choice(l1_categories)
        l2 = np.random.choice(l2_categories)
        l3 = np.random.choice(l3_categories)
        products.append({"product_id": f"P{i + 1:03d}", "L1": l1, "L2": l2, "L3": l3})

    products_df = pd.DataFrame(products)

    # Generate clients
    clients = [f"Client_{i + 1:03d}" for i in range(n_clients)]

    # Generate monthly dates (36 months of historical data)
    dates = pd.date_range(start="2022-01-01", periods=n_months, freq="M")

    data = []

    for product in tqdm(products, desc="Creating sample data"):
        product_id = product["product_id"]

        # Product-specific parameters
        base_demand = np.random.uniform(10, 500)  # Monthly units per client
        trend = np.random.uniform(-0.02, 0.02)  # Monthly trend
        seasonality_amp = np.random.uniform(0.1, 0.4)  # Seasonal amplitude
        noise_level = np.random.uniform(0.1, 0.3)  # Demand variability

        for client in clients:
            initial_stock = np.random.uniform(50, 1000)  # Initial inventory

            for i, date in enumerate(dates):
                # Seasonal pattern (higher in Q4, lower in Q1)
                seasonal = seasonality_amp * np.sin(2 * np.pi * (date.month - 1) / 12)

                # Trend component
                trend_component = trend * i

                # Random noise
                noise = np.random.normal(0, noise_level)

                # Calculate demand (sales)
                demand = max(0, base_demand * (1 + trend_component + seasonal + noise))

                # Handle fire event (March 2024 - zero inventory and sales)
                if date >= pd.Timestamp("2024-03-01"):
                    initial_stock = 0
                    dispatched_quantity = 0
                    final_inventory = 0
                else:
                    # Normal operations
                    dispatched_quantity = min(demand, initial_stock)
                    final_inventory = initial_stock - dispatched_quantity

                    # Update stock for next period (simplified replenishment)
                    initial_stock = final_inventory + np.random.uniform(0, 200)

                data.append(
                    {
                        "date": date,
                        "product_id": product_id,
                        "client_name": client,
                        "initial_inventory": initial_stock,
                        "dispatched_quantity": dispatched_quantity,
                        "final_inventory": final_inventory,
                        "L1": product["L1"],
                        "L2": product["L2"],
                        "L3": product["L3"],
                    }
                )

    df = pd.DataFrame(data)

    # Aggregate to company level for forecasting
    company_level = (
        df.groupby(["product_id", "date"])
        .agg(
            {
                "dispatched_quantity": "sum",
                "initial_inventory": "sum",
                "final_inventory": "sum",
                "L1": "first",
                "L2": "first",
                "L3": "first",
            }
        )
        .reset_index()
    )

    # Rename for consistency with forecasting pipeline
    company_level = company_level.rename(
        columns={"product_id": "series_id", "dispatched_quantity": "sales"}
    )

    return company_level


def create_product_hierarchy(products_df: pd.DataFrame) -> pd.DataFrame:
    """Create product hierarchy mapping from company-level data"""
    hierarchy = products_df[["product_id", "L1", "L2", "L3"]].copy()
    hierarchy = hierarchy.rename(columns={"product_id": "series_id"})
    return hierarchy


def aggregate_to_company_level(client_data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate client-level inventory and sales data to company level for forecasting.
    Expected columns: date, product_id/client_name, initial_inventory, dispatched_quantity, final_inventory
    """
    # Group by product and date, sum quantities
    company_level = (
        client_data.groupby(["product_id", "date"])
        .agg(
            {
                "dispatched_quantity": "sum",
                "initial_inventory": "sum",
                "final_inventory": "sum",
            }
        )
        .reset_index()
    )

    # Add product hierarchy if available
    if "L1" in client_data.columns:
        hierarchy_cols = ["product_id", "L1", "L2", "L3"]
        hierarchy = client_data[hierarchy_cols].drop_duplicates()
        company_level = company_level.merge(hierarchy, on="product_id", how="left")

    # Rename for consistency
    company_level = company_level.rename(
        columns={"product_id": "series_id", "dispatched_quantity": "sales"}
    )

    return company_level


def save_processed_data(df: pd.DataFrame, name: str, processed_dir: Path):
    output_path = processed_dir / f"{name}.parquet"
    df.to_parquet(output_path, index=False)
    print(f"Saved {name} to {output_path}")


def load_processed_data(name: str, processed_dir: Path) -> pd.DataFrame:
    input_path = processed_dir / f"{name}.parquet"
    return pd.read_parquet(input_path)
