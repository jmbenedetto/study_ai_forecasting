import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = BASE_DIR / 'models'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'

HORIZON = 90
N_SERIES = 405000

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1

HIGH_TURNOVER_THRESHOLD = 0.5
MED_TURNOVER_THRESHOLD = 0.1

HIGH_VOLATILITY_THRESHOLD = 1.0

LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 255,
    'min_data_in_leaf': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'verbose': -1,
    'num_threads': -1
}

EARLY_STOPPING_ROUNDS = 100
N_FOLDS = 5

LAG_FEATURES = [7, 14, 21, 28, 56]
ROLLING_WINDOWS = [7, 14, 28]
EMA_WINDOWS = [7, 14, 28]
