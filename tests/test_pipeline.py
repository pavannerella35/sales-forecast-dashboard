"""Smoke tests for the retail demand forecasting pipeline."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

import warnings
warnings.filterwarnings("ignore")

import generate_data
from forecast import forecast_series


def test_generate_data():
    df = generate_data.generate(n_days=200, seed=1)
    assert len(df) == 200 * len(generate_data.STORES) * len(generate_data.CATEGORIES)
    assert (df["units_sold"] >= 0).all()
    print("test_generate_data passed")


def test_forecast_one_series():
    df = generate_data.generate(n_days=200, seed=1)
    group = df[(df.store == "Store_A") & (df.category == "Electronics")][["date", "units_sold"]]
    result = forecast_series(group, "Store_A", "Electronics")
    assert result["prophet_mape"] > 0
    assert len(result["forecast_df"]) == 30
    print(f"test_forecast_one_series passed (Prophet MAPE={result['prophet_mape']:.1f}%)")


if __name__ == "__main__":
    test_generate_data()
    test_forecast_one_series()
    print("All tests passed.")
