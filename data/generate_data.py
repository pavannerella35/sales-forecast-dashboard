"""
generate_data.py
Creates 2 years of synthetic daily retail sales data across multiple stores
and product categories, with weekly + yearly seasonality, a holiday bump,
and a gradual upward trend -- enough structure for forecasting to be
meaningful without needing a real dataset.
"""
import os

import numpy as np
import pandas as pd

OUT_PATH = os.path.join(os.path.dirname(__file__), "sales.csv")
STORES = ["Store_A", "Store_B", "Store_C", "Store_D"]
CATEGORIES = ["Electronics", "Apparel", "Home_Goods"]
START_DATE = "2024-01-01"
N_DAYS = 730
SEED = 7


def generate(n_days: int = N_DAYS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START_DATE, periods=n_days, freq="D")

    base_demand = {"Electronics": 120, "Apparel": 90, "Home_Goods": 60}
    store_multiplier = {"Store_A": 1.3, "Store_B": 1.0, "Store_C": 0.8, "Store_D": 0.6}

    rows = []
    for store in STORES:
        for category in CATEGORIES:
            t = np.arange(n_days)
            trend = 1 + 0.00035 * t  # gradual growth over 2 years
            weekly = 1 + 0.25 * np.sin(2 * np.pi * (t % 7) / 7 + 1.5)  # weekend lift
            yearly = 1 + 0.20 * np.sin(2 * np.pi * t / 365.25 - 1.2)  # seasonal category demand
            holiday_bump = np.where(
                (dates.month == 11) & (dates.day >= 20) | ((dates.month == 12) & (dates.day <= 26)),
                1.6,
                1.0,
            )
            noise = rng.normal(1.0, 0.08, size=n_days)

            demand = (
                base_demand[category]
                * store_multiplier[store]
                * trend
                * weekly
                * yearly
                * holiday_bump
                * noise
            )
            units_sold = np.round(np.clip(demand, 5, None)).astype(int)

            rows.append(
                pd.DataFrame({"date": dates, "store": store, "category": category, "units_sold": units_sold})
            )

    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    df = generate()
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Stores: {df['store'].nunique()}, Categories: {df['category'].nunique()}")
