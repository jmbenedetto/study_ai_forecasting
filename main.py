import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from src.data.load_data import (
    create_sample_data,
    save_processed_data,
    load_processed_data,
)
from src.data.feature_engineering import prepare_features
from src.models.train_lgbm import (
    prepare_for_training,
    train_model,
    evaluate_model,
    save_model,
)
from src.models.predict_lgbm import predict_series, save_predictions
from src.utils.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    HORIZON,
    LAG_FEATURES,
    ROLLING_WINDOWS,
    EMA_WINDOWS,
)


def main():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Creating sample data...")
    sales_data = create_sample_data(n_products=100, n_months=36)
    print(
        f"Created {len(sales_data)} records for {sales_data['series_id'].nunique()} products"
    )

    print("\nPreparing features...")
    features_df = prepare_features(
        sales_data,
        lags=LAG_FEATURES,
        rolling_windows=ROLLING_WINDOWS,
        ema_windows=EMA_WINDOWS,
        segment=True,
    )
    print(f"Features shape: {features_df.shape}")

    print("\nSplitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = prepare_for_training(
        features_df
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    print("\nTraining model...")
    model = train_model(X_train, y_train, X_val, y_val)

    print("\nEvaluating model...")
    metrics = evaluate_model(model, X_test, y_test, X_train, y_train)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nSaving model...")
    save_model(model, MODELS_DIR / "lgbm_model.pkl")

    print("\nMaking predictions for a sample series...")
    sample_series_id = sales_data["series_id"].iloc[0]
    historical_data = features_df[features_df["series_id"] == sample_series_id].copy()

    predictions = predict_series(
        model, sample_series_id, historical_data, horizon=HORIZON
    )
    print(f"Predicted {len(predictions)} days ahead for {sample_series_id}")
    print(predictions.head())

    print("\nSaving predictions...")
    save_predictions(predictions, PROCESSED_DATA_DIR / "predictions.parquet")

    print("\nSaving historical sales data...")
    sales_data_for_app = sales_data[["series_id", "date", "sales"]].copy()
    sales_data_for_app.to_parquet(
        PROCESSED_DATA_DIR / "historical_sales.parquet", index=False
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
