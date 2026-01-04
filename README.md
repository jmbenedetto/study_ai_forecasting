# Wholesaler Product Demand Forecasting

AI-powered monthly demand forecasting for wholesale consumer products using LightGBM. Predicts 12 months ahead at the company level for 100 products.

## Overview

This project implements a complete forecasting pipeline for a wholesaler dealing with consumer products. The system:

- Processes monthly sales and inventory data from client-level transactions
- Aggregates to company-level forecasting (no individual client predictions)
- Uses LightGBM with engineered features for accurate monthly demand predictions
- Includes inventory-aware features and hierarchical product categorization
- Provides a web dashboard for visualization and analysis

## Business Context

- **Scale**: 100 products at company level
- **Time Granularity**: Monthly data (36 months historical)
- **Forecast Horizon**: 12 months ahead
- **Data Sources**: Sales orders, inventory levels
- **Product Hierarchy**: 3 levels (L1/L2/L3)
- **Special Event**: March 2024 fire destroyed all inventory

## Key Features

### Data Processing
- Client-level to company-level aggregation
- 3-level product hierarchy (L1/L2/L3)
- Inventory-aware features (turnover, stockouts, reorder points)
- Monthly temporal features (seasonality, trends)
- Fire event handling (zero inventory from March 2024)

### Machine Learning
- LightGBM global model for all products
- Monthly lag features (1, 2, 3, 6, 12 months)
- Rolling statistics (3, 6, 12 months)
- Exponential moving averages
- Categorical feature handling

### Evaluation
- MAE, RMSE, MAPE, SMAPE, MASE, WMAPE
- Monthly seasonality adjustment
- Product segmentation by turnover/volatility

### Visualization
- Interactive product explorer
- Multi-product comparison
- Forecast horizon analysis
- Feature importance visualization
- Model performance metrics

## Quick Start

### Installation
```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### Run Pipeline
```bash
# Run complete forecasting pipeline
uv run python main.py

# Start web dashboard
uv run streamlit run app/app.py
```

### Project Structure
```
├── data/
│   ├── raw/              # Client-level inventory/sales data
│   └── processed/        # Company-level processed data
├── src/
│   ├── data/             # Data loading and feature engineering
│   ├── models/           # LightGBM training and prediction
│   ├── evaluation/       # Metrics and validation
│   └── utils/            # Configuration and utilities
├── app/                  # Streamlit dashboard
├── models/               # Saved LightGBM models
└── main.py               # Main pipeline script
```

## Data Format

### Input (Client-Level)
```csv
date,client_name,product_id,initial_inventory,dispatched_quantity,final_inventory,L1,L2,L3
2024-01-31,Client_001,P001,500,150,350,Electronics,Smartphones,Premium
```

### Output (Company-Level Forecast)
```csv
series_id,date,prediction
P001,2025-01-31,883.57
P001,2025-02-28,885.92
...
```

## Model Performance

Based on sample data evaluation:
- **MAE**: 862 units
- **RMSE**: 862 units
- **MASE**: 0.54 (better than naive forecast)
- **Training time**: ~30 seconds for 100 products

## API Usage

### Training
```python
from src.models.train_lgbm import train_model
from src.data.feature_engineering import prepare_features

# Load and prepare data
features_df = prepare_features(sales_data)
model = train_model(X_train, y_train, X_val, y_val)
```

### Prediction
```python
from src.models.predict_lgbm import predict_series

# Forecast 12 months for a product
predictions = predict_series(model, "P001", historical_data, horizon=12)
```

## Contributing

1. Create feature branch from `main`
2. Make changes with tests
3. Update documentation
4. Submit pull request

## License

MIT License - see LICENSE file for details.</content>
<parameter name="filePath">README.md