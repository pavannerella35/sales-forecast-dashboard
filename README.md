# Retail Demand Forecasting Dashboard

A time-series forecasting pipeline that predicts daily product demand across multiple retail stores, with an interactive dashboard for exploring forecasts by store and product category — the same time-series + BI-visualization pattern used in production resource/demand forecasting systems, applied here to a general retail sales dataset.

## What it does

- Generates 2 years of synthetic daily sales data across 4 stores and 3 product categories, with realistic seasonality (weekly + yearly), a holiday bump, and a gradual trend.
- Trains a Prophet forecasting model per store/category series and produces a 30-day forward forecast with uncertainty intervals.
- Trains a classical ARIMA baseline for comparison and reports MAE/MAPE for both.
- Builds an interactive Plotly dashboard (single self-contained HTML file) to explore actual vs. forecasted demand, filterable by store and category.

## Why this project

Demonstrates the time-series forecasting + visualization/reporting skill set used in production demand and resource-planning systems: seasonal decomposition, model comparison (Prophet vs. ARIMA), forecast uncertainty, and translating forecasts into a stakeholder-facing dashboard.

## Tech stack

Python, Prophet, statsmodels (ARIMA), pandas, Plotly.

## Project structure

```
project-3-retail-demand-forecasting/
├── data/generate_data.py       # Synthetic multi-store, multi-category sales generator
├── src/
│   ├── forecast.py              # Prophet + ARIMA forecasting, MAE/MAPE comparison
│   └── dashboard.py              # Builds the interactive Plotly HTML dashboard
├── tests/test_pipeline.py
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python data/generate_data.py        # writes data/sales.csv
python src/forecast.py               # trains Prophet + ARIMA, prints MAE/MAPE
python src/dashboard.py              # writes data/dashboard.html — open in a browser
```
