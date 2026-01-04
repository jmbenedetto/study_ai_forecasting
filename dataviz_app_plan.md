# DataViz App Plan for Sales Forecasting

## Data Structure Understanding

Your forecasting system generates:
- **Historical sales data**: `series_id`, `date`, `sales` columns (monthly)
- **Predictions**: `series_id`, `date`, `prediction` columns (12-month horizon)
- **Inventory data**: `initial_inventory`, `final_inventory`, `inventory_turnover`
- **Features**: Lags (1,2,3,6,12 months), rolling windows, EMA, temporal features, inventory metrics
- **Product hierarchy**: L1/L2/L3 categorization
- **Metrics**: MAE, RMSE, MAPE, SMAPE, MASE, WMAPE (monthly seasonality)

---

## Recommended Tech Stack: Streamlit

**Why Streamlit?**
- Python-native, minimal boilerplate
- Built-in plotting with Plotly/Altair
- Easy file I/O for parquet/pickle
- Auto-reloads during development
- Can be deployed as standalone web app

---

## Proposed Dashboard Features

### 1. **Overview Page**
- Key metrics summary (total series, forecast horizon, model performance)
- Aggregate sales chart (all series combined - historical vs forecast)
- Distribution of predictions by series
- Quick filters for date range and series selection

### 2. **Series Explorer**
- Dropdown to select specific series_id
- Interactive time series plot: historical sales + forecast predictions
- Toggle for showing historical period vs forecast horizon
- Zoom/pan controls for detailed inspection
- Highlight confidence intervals (if available)

### 3. **Multiple Series Comparison**
- Select multiple series to overlay on same chart
- Compare sales patterns across different series
- Identify outliers or anomalies
- Group by turnover segment (high/medium/low)

### 4. **Forecast Horizon Analysis**
- Breakdown of predictions by forecast day (1-90)
- Heatmap showing prediction confidence over time
- Error distribution across forecast horizon
- Day-of-week/seasonal pattern analysis in forecasts

### 5. **Performance Metrics Dashboard**
- Display evaluation metrics (MAE, RMSE, MAPE, SMAPE, WMAPE)
- Metrics by segment (if segmented predictions available)
- Residual plots (actual vs prediction)
- Error distribution histogram

### 6. **Feature Insights** (Optional Advanced)
- Feature importance bar chart from LightGBM model
- Correlation heatmap of key features
- Time series decomposition view

---

## Implementation Structure

```
app/
├── app.py                    # Main Streamlit application
├── pages/                    # Multi-page support (optional)
│   ├── 1_overview.py
│   ├── 2_series_explorer.py
│   ├── 3_comparison.py
│   └── 4_metrics.py
├── utils/
│   ├── data_loader.py        # Load parquet/pickle files
│   └── plotting.py           # Reusable plotting functions
└── requirements_app.txt      # Additional dependencies
```

---

## Key Dependencies

```
streamlit>=1.28.0
plotly>=5.17.0                # Interactive plots
altair>=5.0.0                 # Statistical visualizations
```

---

## User Flow

1. **Load data**: App auto-detects `data/processed/predictions.parquet` and `models/lgbm_model.pkl`
2. **Select page**: Navigate between overview, series explorer, comparison, metrics
3. **Filter data**: Use sidebar to filter by series_id, date range, segment
4. **Interact**: Zoom/pan plots, toggle features, download charts
5. **Export**: Option to download filtered data as CSV/parquet

---

## Clarification Questions

Before implementation, please clarify:

1. **Historical data availability**: Do you want the app to regenerate historical sales data or load from saved parquet files?

2. **Multi-series vs single series**: Should predictions include multiple series (currently only 1 series in predictions)?

3. **Model retraining**: Should the app support on-demand model retraining or just visualization of existing predictions?

4. **Deployment preference**: Local development only, or planning to deploy (Streamlit Cloud, Docker, etc.)?

5. **Confidence intervals**: Should I generate prediction intervals (requires additional logic) or just point forecasts?

6. **Real-time updates**: Does the app need to auto-refresh when new predictions are generated?
