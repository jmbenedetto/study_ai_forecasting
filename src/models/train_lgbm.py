import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import train_test_split
from pathlib import Path
import optuna
from tqdm import tqdm
import warnings
import pickle

warnings.filterwarnings("ignore")

from ..utils.config import (
    LGBM_PARAMS,
    EARLY_STOPPING_ROUNDS,
    N_FOLDS,
    LAG_FEATURES,
    ROLLING_WINDOWS,
    EMA_WINDOWS,
    HIGH_TURNOVER_THRESHOLD,
    MED_TURNOVER_THRESHOLD,
    HIGH_VOLATILITY_THRESHOLD,
)
from ..data.feature_engineering import prepare_features
from ..evaluation.metrics import evaluate_predictions


def prepare_for_training(
    df: pd.DataFrame, train_split: float = 0.7, val_split: float = 0.2
):
    df = df.sort_values("date")
    n = len(df)
    train_end = int(n * train_split)
    val_end = int(n * (train_split + val_split))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    feature_cols = [
        col for col in df.columns if col not in ["series_id", "date", "sales"]
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["sales"]
    X_val = val_df[feature_cols]
    y_val = val_df["sales"]
    X_test = test_df[feature_cols]
    y_test = test_df["sales"]

    categorical_cols = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    for col in categorical_cols:
        X_train[col] = X_train[col].astype("category")
        X_val[col] = X_val[col].astype("category")
        X_test[col] = X_test[col].astype("category")

    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols


def train_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict | None = None,
    categorical_cols: list[str] | None = None,
) -> lgb.LGBMRegressor:
    if params is None:
        params = LGBM_PARAMS.copy()

    if categorical_cols is None:
        categorical_cols = X_train.select_dtypes(include=["category"]).columns.tolist()

    train_data = lgb.Dataset(
        X_train, label=y_train, categorical_feature=categorical_cols
    )
    val_data = lgb.Dataset(
        X_val, label=y_val, categorical_feature=categorical_cols, reference=train_data
    )

    callbacks = [
        lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)
    ]

    model = lgb.train(
        params,
        train_data,
        num_boost_round=10000,
        valid_sets=[train_data, val_data],
        callbacks=callbacks,
    )

    return model


def evaluate_model(
    model: lgb.LGBMRegressor,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> dict:
    y_pred = model.predict(X_test)
    metrics = evaluate_predictions(y_test.values, y_pred, y_train.values)
    return metrics


def get_feature_importance(
    model: lgb.LGBMRegressor, feature_cols: list[str]
) -> pd.DataFrame:
    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": model.feature_importance(importance_type="gain"),
        }
    )
    importance = importance.sort_values("importance", ascending=False).reset_index(
        drop=True
    )
    return importance


def train_by_segment(
    df: pd.DataFrame,
    segment_col: str = "turnover_segment",
    segment: str = "high",
) -> lgb.LGBMRegressor:
    segment_df = df[df[segment_col] == segment].copy()

    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = prepare_for_training(
        segment_df
    )

    model = train_model(X_train, y_train, X_val, y_val)

    return model, (X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)


def cross_validate(
    df: pd.DataFrame,
    n_folds: int = N_FOLDS,
) -> dict:
    df = df.sort_values("date")
    feature_cols = [
        col for col in df.columns if col not in ["series_id", "date", "sales"]
    ]

    tscv = TimeSeriesSplit(n_splits=n_folds)

    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(df)):
        print(f"Fold {fold + 1}/{n_folds}")

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        X_train = train_df[feature_cols]
        y_train = train_df["sales"]
        X_val = val_df[feature_cols]
        y_val = val_df["sales"]

        categorical_cols = X_train.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        for col in categorical_cols:
            X_train[col] = X_train[col].astype("category")
            X_val[col] = X_val[col].astype("category")

        model = train_model(X_train, y_train, X_val, y_val)

        y_pred = model.predict(X_val)
        metrics = evaluate_predictions(y_val.values, y_pred)
        cv_scores.append(metrics)

    cv_results = pd.DataFrame(cv_scores)
    mean_results = cv_results.mean().to_dict()

    return mean_results


def optimize_hyperparameters(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 50,
) -> dict:
    categorical_cols = X_train.select_dtypes(include=["category"]).columns.tolist()

    def objective(trial):
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": 1,
            "verbose": -1,
        }

        train_data = lgb.Dataset(
            X_train, label=y_train, categorical_feature=categorical_cols
        )
        val_data = lgb.Dataset(
            X_val,
            label=y_val,
            categorical_feature=categorical_cols,
            reference=train_data,
        )

        callbacks = [
            lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)
        ]

        model = lgb.train(
            params,
            train_data,
            num_boost_round=10000,
            valid_sets=[val_data],
            callbacks=callbacks,
        )

        y_pred = model.predict(X_val)
        rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))

        return rmse

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study.best_params


def save_model(model: lgb.LGBMRegressor, path: Path):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")


def load_model(path: Path) -> lgb.LGBMRegressor:
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"Model loaded from {path}")
    return model
