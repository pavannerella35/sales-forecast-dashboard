"""
forecast.py
Trains a Prophet model and an ARIMA baseline per store/category series,
holds out the last 30 days for evaluation, and reports MAE/MAPE for both.
Also produces a 30-day-forward forecast (with uncertainty intervals from
Prophet) used by dashboard.py.
"""
import logging
import os
import warnings

import numpy as np
import pandas as pd
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales.csv")
FORECAST_OUT = os.path.join(os.path.dirname(__file__), "..", "data", "forecasts.csv")
HOLDOUT_DAYS = 30
FORECAST_HORIZON = 30


def mae(actual, predicted):
    return float(np.mean(np.abs(np.array(actual) - np.array(predicted))))


def mape(actual, predicted):
    actual, predicted = np.array(actual), np.array(predicted)
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def forecast_series(df_series: pd.DataFrame, store: str, category: str) -> dict:
    """Fits Prophet + ARIMA on all-but-last-HOLDOUT_DAYS, evaluates on holdout,
    then refits Prophet on the full series to produce a forward forecast."""
    df_series = df_series.sort_values("date").reset_index(drop=True)
    train = df_series.iloc[:-HOLDOUT_DAYS]
    holdout = df_series.iloc[-HOLDOUT_DAYS:]

    # --- Prophet ---
    prophet_train = train.rename(columns={"date": "ds", "units_sold": "y"})
    prophet_model = Prophet(
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        interval_width=0.8,
    )
    prophet_model.fit(prophet_train)
    holdout_future = prophet_model.make_future_dataframe(periods=HOLDOUT_DAYS)
    prophet_holdout_pred = prophet_model.predict(holdout_future).tail(HOLDOUT_DAYS)["yhat"].values
    prophet_mae = mae(holdout["units_sold"].values, prophet_holdout_pred)
    prophet_mape = mape(holdout["units_sold"].values, prophet_holdout_pred)

    # --- ARIMA baseline ---
    arima_model = ARIMA(train["units_sold"].values, order=(2, 1, 2)).fit()
    arima_holdout_pred = arima_model.forecast(steps=HOLDOUT_DAYS)
    arima_mae = mae(holdout["units_sold"].values, arima_holdout_pred)
    arima_mape = mape(holdout["units_sold"].values, arima_holdout_pred)

    # --- Refit Prophet on full history for the real forward forecast ---
    full_prophet = Prophet(
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        interval_width=0.8,
    )
    full_prophet.fit(df_series.rename(columns={"date": "ds", "units_sold": "y"}))
    future = full_prophet.make_future_dataframe(periods=FORECAST_HORIZON)
    forecast = full_prophet.predict(future).tail(FORECAST_HORIZON)

    forecast_df = pd.DataFrame({
        "date": forecast["ds"].values,
        "store": store,
        "category": category,
        "forecast": forecast["yhat"].values,
        "forecast_lower": forecast["yhat_lower"].values,
        "forecast_upper": forecast["yhat_upper"].values,
    })

    return {
        "store": store, "category": category,
        "prophet_mae": prophet_mae, "prophet_mape": prophet_mape,
        "arima_mae": arima_mae, "arima_mape": arima_mape,
        "forecast_df": forecast_df,
    }


def run_all(data_path: str = DATA_PATH, forecast_out: str = FORECAST_OUT) -> pd.DataFrame:
    df = pd.read_csv(data_path, parse_dates=["date"])
    results, forecast_frames = [], []

    for (store, category), group in df.groupby(["store", "category"]):
        result = forecast_series(group[["date", "units_sold"]], store, category)
        results.append({k: v for k, v in result.items() if k != "forecast_df"})
        forecast_frames.append(result["forecast_df"])
        print(
            f"{store:10s} | {category:12s} | "
            f"Prophet MAE={result['prophet_mae']:6.1f} MAPE={result['prophet_mape']:5.1f}% | "
            f"ARIMA MAE={result['arima_mae']:6.1f} MAPE={result['arima_mape']:5.1f}%"
        )

    results_df = pd.DataFrame(results)
    print(f"\nAverage Prophet MAPE: {results_df['prophet_mape'].mean():.1f}%")
    print(f"Average ARIMA MAPE:   {results_df['arima_mape'].mean():.1f}%")

    all_forecasts = pd.concat(forecast_frames, ignore_index=True)
    all_forecasts.to_csv(forecast_out, index=False)
    print(f"\nForward forecasts saved -> {forecast_out}")
    return results_df


if __name__ == "__main__":
    run_all()
