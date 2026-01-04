# AGENTS.md

This file provides guidelines for agentic coding assistants working on this repository.

## Project Overview

Wholesaler product demand forecasting using LightGBM for monthly time series predictions. The project provides:
- Monthly time series feature engineering (lags, rolling windows, EMA, inventory features)
- LightGBM global model training with validation and early stopping
- Batch prediction for 12-month horizons
- Model evaluation with multiple metrics (MAE, RMSE, MAPE, SMAPE, MASE, WMAPE)
- Inventory-aware forecasting with fire event handling

## Build and Run Commands

### Run main pipeline
```bash
python main.py
```

### Run with uv
```bash
uv run python main.py
```

### Install dependencies
```bash
uv sync
# or
pip install -r requirements.txt
```

### Testing
No test framework is currently configured. When adding tests:
- Use pytest (add to requirements if needed)
- Run all tests: `pytest`
- Run single test: `pytest path/to/test_file.py::test_function_name`
- Run with coverage: `pytest --cov=src`

### Linting and Formatting
No linting tools configured. Recommended to add:
- Ruff for fast linting and formatting: `ruff check .` / `ruff format .`
- MyPy for type checking: `mypy src/`

## Code Style Guidelines

### Imports
- Standard library imports first, then third-party, then local imports
- Use absolute imports within the package: `from ..utils.config import ...`
- Use `Path` from pathlib for all file path operations
- Example:
```python
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from ..utils.config import LGBM_PARAMS
```

### Type Hints
- Use modern Python 3.10+ union syntax: `str | Path` instead of `Union[str, Path]`
- Use `Optional` for nullable types: `Optional[pd.DataFrame]`
- Always specify return types for public functions
- Use generic types with built-in syntax: `list[int]`, `dict[str, str]`
- Example:
```python
def train_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    params: dict | None = None,
) -> lgb.LGBMRegressor:
    ...
```

### Naming Conventions
- Functions and variables: `snake_case`
- Constants: `UPPER_SNAKE_CASE` (defined in config.py)
- Class names: `PascalCase` (if needed)
- Feature columns: descriptive snake_case with feature type prefix: `sales_lag_7`, `sales_rolling_mean_14`

### Function Design
- Keep functions focused and modular (single responsibility)
- Feature engineering functions should return a copy of the input DataFrame
- Use `df.copy()` explicitly when modifying DataFrames to avoid side effects
- Data processing functions should use groupby operations for efficiency

### Error Handling
- Suppress warnings with `warnings.filterwarnings("ignore")` in data loading modules
- Print warnings for missing optional files, don't raise exceptions
- Use warnings module rather than prints for production code
- Example:
```python
if not path.exists():
    print(f"Warning: {path} not found")
    return None
```

### Configuration
- All hyperparameters and constants in `src/utils/config.py`
- Import from config module rather than hardcoding values
- Configuration uses UPPER_SNAKE_CASE for all constants

### Data Processing
- Always sort DataFrames by date before time series operations: `df.sort_values("date")`
- Use `.values` to extract numpy arrays from pandas Series when passing to sklearn/LightGBM
- Handle categorical features by converting to `category` dtype for LightGBM
- Use `pd.to_datetime()` for all date conversions

### Progress and Logging
- Use `tqdm` for progress bars on long-running operations
- Use print statements for progress updates in main.py
- Keep print messages concise and informative

### File I/O
- Use parquet format for data persistence: `df.to_parquet(path, index=False)`
- Use pickle for model saving/loading
- Create directories with `Path.mkdir(parents=True, exist_ok=True)`

## Project Structure

```
src/
├── data/
│   ├── load_data.py          # Data loading and sample data generation
│   └── feature_engineering.py  # Feature creation (lags, rolling, temporal, etc.)
├── models/
│   ├── train_lgbm.py        # Model training, validation, hyperparameter tuning
│   └── predict_lgbm.py      # Recursive prediction for time series
├── evaluation/
│   └── metrics.py           # Evaluation metrics (MAE, RMSE, MAPE, etc.)
└── utils/
    └── config.py             # All configuration constants
```

## Adding New Features

When adding features:
1. Create feature engineering functions in `src/data/feature_engineering.py`
2. Follow existing pattern: `add_<feature_name>_features()`
3. Return a copy of the DataFrame
4. Update feature lists in config.py if needed
5. Add to `prepare_features()` function with appropriate parameters

When adding new models:
1. Place in appropriate module in `src/models/`
2. Follow existing train/predict pattern
3. Add evaluation using metrics from `src/evaluation/metrics.py`
