"""
dashboard.py
Builds a single self-contained interactive HTML dashboard (Plotly) showing
actual historical demand plus the forward forecast (with uncertainty band),
filterable by store and category via dropdown menus.
"""
import os

import pandas as pd
import plotly.graph_objects as go

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales.csv")
FORECAST_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "forecasts.csv")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dashboard.html")
HISTORY_DAYS_SHOWN = 120  # trailing window of actuals to keep the chart readable


def build_dashboard(data_path: str = DATA_PATH, forecast_path: str = FORECAST_PATH, out_path: str = OUT_PATH):
    sales = pd.read_csv(data_path, parse_dates=["date"])
    forecasts = pd.read_csv(forecast_path, parse_dates=["date"])

    stores = sorted(sales["store"].unique())
    categories = sorted(sales["category"].unique())

    fig = go.Figure()
    trace_keys = []  # (store, category) per pair of traces added, in order

    for store in stores:
        for category in categories:
            hist = (
                sales[(sales.store == store) & (sales.category == category)]
                .sort_values("date")
                .tail(HISTORY_DAYS_SHOWN)
            )
            fc = forecasts[(forecasts.store == store) & (forecasts.category == category)].sort_values("date")

            visible = (store == stores[0] and category == categories[0])

            fig.add_trace(go.Scatter(
                x=hist["date"], y=hist["units_sold"], mode="lines", name="Actual",
                line=dict(color="#2563eb"), visible=visible,
            ))
            fig.add_trace(go.Scatter(
                x=fc["date"], y=fc["forecast"], mode="lines", name="Forecast",
                line=dict(color="#f97316", dash="dash"), visible=visible,
            ))
            fig.add_trace(go.Scatter(
                x=pd.concat([fc["date"], fc["date"][::-1]]),
                y=pd.concat([fc["forecast_upper"], fc["forecast_lower"][::-1]]),
                fill="toself", fillcolor="rgba(249,115,22,0.15)", line=dict(color="rgba(0,0,0,0)"),
                name="Forecast interval (80%)", visible=visible,
            ))
            trace_keys.append((store, category))

    buttons = []
    n_pairs = len(trace_keys)
    for i, (store, category) in enumerate(trace_keys):
        visibility = [False] * (n_pairs * 3)
        visibility[i * 3: i * 3 + 3] = [True, True, True]
        buttons.append(dict(
            label=f"{store} / {category}",
            method="update",
            args=[{"visible": visibility}, {"title": f"Demand Forecast — {store} / {category}"}],
        ))

    fig.update_layout(
        title=f"Demand Forecast — {trace_keys[0][0]} / {trace_keys[0][1]}",
        updatemenus=[dict(active=0, buttons=buttons, x=1.0, xanchor="right", y=1.15, yanchor="top")],
        xaxis_title="Date", yaxis_title="Units Sold",
        template="plotly_white", height=600,
        legend=dict(orientation="h", y=-0.15),
    )

    fig.write_html(out_path, include_plotlyjs="cdn")
    print(f"Dashboard saved -> {out_path}")
    print(f"Store/category combinations: {n_pairs}")


if __name__ == "__main__":
    build_dashboard()
