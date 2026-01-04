import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Wholesaler forecasting configuration
HORIZON = 12  # 12 months ahead
N_SERIES = 100  # 100 products at company level
FREQUENCY = "M"  # Monthly data

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1

# Adjusted thresholds for monthly wholesaler volumes
HIGH_TURNOVER_THRESHOLD = 50  # Monthly units
MED_TURNOVER_THRESHOLD = 10  # Monthly units

HIGH_VOLATILITY_THRESHOLD = 1.0

# Inventory thresholds
LOW_STOCK_THRESHOLD = 0.1  # 10% of average monthly demand
REORDER_POINT_THRESHOLD = 0.2  # 20% of average monthly demand

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 255,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "num_threads": -1,
}

EARLY_STOPPING_ROUNDS = 100
N_FOLDS = 5

# Monthly lag features (1, 2, 3, 6, 12 months)
LAG_FEATURES = [1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]
EMA_WINDOWS = [3, 6, 12]
