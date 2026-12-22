"""Compare stock with the 7-day forecast, one day at a time, for each product and warehouse.

Deliveries that may arrive are NOT counted here, because none of them is certain.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from compare_forecasts import RESULTS
from forecast import CLEAN, SERIES

RATINGS = ["Low", "Medium", "High"]


def run_down(stock, demand):
    """Return units short and the first day (1 to 7) that stock cannot cover demand."""
    left = stock - np.cumsum(demand)
    short_days = np.flatnonzero(left < -0.5)  # ignore less than half a unit
    if len(short_days) == 0:
        return 0.0, None
    return float(-left[-1]), int(short_days[0]) + 1


def rate(short_likely, short_high):
    """High: runs out on the likely forecast. Medium: only on the high one. Low: neither."""
    return "High" if short_likely > 0 else "Medium" if short_high > 0 else "Low"


def check(stock, forecast):
    """`stock`: units per pair. `forecast`: Date, product, warehouse, likely, high."""
    rows = []
    for pair, days in forecast.sort_values("Date").groupby(SERIES):
        units = float(stock.loc[pair])
        short_likely, day = run_down(units, days["likely"].to_numpy())
        short_high, _ = run_down(units, days["high"].to_numpy())
        rows.append({**dict(zip(SERIES, pair)), "stock": units,
                     "likely_demand": days["likely"].sum(), "high_demand": days["high"].sum(),
                     "runs_out_on": days["Date"].iloc[day - 1] if day else pd.NaT,
                     "short_likely": short_likely, "short_high": short_high,
                     "rating": rate(short_likely, short_high)})
    return pd.DataFrame(rows)


def stock_on(date):
    df = pd.read_csv(CLEAN / "demand.csv", parse_dates=["Date"])
    return df[df["Date"] == date].set_index(SERIES)["Closing_Stock"]


def heatmap(result):
    cells = result.set_index(SERIES)
    grid = cells["rating"].map(RATINGS.index).unstack()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.pcolormesh(grid.to_numpy(), cmap=ListedColormap(["#f1e9df", "#e6b980", "#c2541b"]),
                  vmin=0, vmax=2, edgecolors="white", linewidth=3)
    for r, product in enumerate(grid.index):
        for c, warehouse in enumerate(grid.columns):
            x = cells.loc[(product, warehouse)]
            text = "Low"
            if x["rating"] == "High":
                text = f"High: {x['short_likely']:.0f} short\nfrom {x['runs_out_on']:%d %b}"
            elif x["rating"] == "Medium":
                text = f"Medium: up to {x['short_high']:.0f} short"
            ax.text(c + .5, r + .5, text, ha="center", va="center", fontsize=9,
                    color="white" if x["rating"] == "High" else "#3b332c")
    ax.set_xticks(np.arange(len(grid.columns)) + .5, grid.columns)
    ax.set_yticks(np.arange(len(grid)) + .5, grid.index)
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.suptitle("Shortage risk, 29 Sep to 5 Oct, before any deliveries", x=0.02, ha="left", color="#3b332c")
    fig.tight_layout()
    fig.savefig(RESULTS / "shortage_heatmap.png", dpi=150)


if __name__ == "__main__":
    forecast = pd.read_csv(RESULTS / "forecast_daily.csv", parse_dates=["Date"])
    today = forecast["Date"].min() - pd.Timedelta(days=1)
    result = check(stock_on(today), forecast).sort_values("short_likely", ascending=False)
    assert len(result) == 30
    assert (result["short_high"] >= result["short_likely"]).all()
    result.round(1).to_csv(RESULTS / "shortages.csv", index=False)
    heatmap(result)

    print(result["rating"].value_counts().to_string(), "\n")
    print(result[result["rating"] != "Low"].round(0).to_string(index=False), "\n")
    print(result.groupby("Product_ID")[["stock", "likely_demand", "short_likely", "short_high"]].sum()
          .sort_values("short_likely", ascending=False).round(0).to_string())
