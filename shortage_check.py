"""Compare stock with the 7-day forecast, one day at a time, for each product and warehouse.

Run on its own, this counts NO deliveries, because none is certain. supplier_check.py adds the likely ones.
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


def run_down(stock, demand, arriving=None):
    """Return units short and the first day (1 to 7) that stock cannot cover demand.

    Stock arriving on a day can be sold that day, as in the data. It cannot undo earlier missed orders.
    """
    short, first_day = 0.0, None
    for i, wanted in enumerate(demand):
        available = stock + (0 if arriving is None else arriving[i])
        short += max(wanted - available, 0)
        stock = max(available - wanted, 0)
        if short > 0.5 and first_day is None:  # ignore less than half a unit
            first_day = i + 1
    return (float(short), first_day) if first_day else (0.0, None)


def rate(short_likely, short_high):
    """High: runs out on the likely forecast. Medium: only on the high one. Low: neither."""
    return "High" if short_likely > 0 else "Medium" if short_high > 0 else "Low"


def check(stock, forecast, arrivals=None):
    """`stock`: units per pair. `forecast`: Date, product, warehouse, likely, high.
    `arrivals` (optional): units per product, warehouse and date."""
    rows = []
    for pair, days in forecast.sort_values("Date").groupby(SERIES):
        units = float(stock.loc[pair])
        coming = None if arrivals is None else [arrivals.get((*pair, d), 0) for d in days["Date"]]
        short_likely, day = run_down(units, days["likely"].to_numpy(), coming)
        short_high, _ = run_down(units, days["high"].to_numpy(), coming)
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
