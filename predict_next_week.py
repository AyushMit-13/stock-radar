"""Forecast the next 7 days with the chosen method: a likely figure and a high figure."""
import pandas as pd

from compare_forecasts import CHECK, CHOOSE, RESULTS
from forecast import CHOSEN, METHODS, SERIES, load_demand


def past_ratios():
    """Actual / forecast weekly demand for the chosen method in the past test weeks."""
    bt = pd.read_csv(RESULTS / "backtest.csv", parse_dates=["today"])
    week = bt[bt["method"] == CHOSEN].groupby(["today", *SERIES])[["forecast", "actual"]].sum()
    return week["actual"] / week["forecast"]


if __name__ == "__main__":
    ratio = past_ratios()
    today = ratio.index.get_level_values("today")

    # Test the high figure: set it on the first 5 weeks, then see how often it held in the last 3.
    trial = ratio[today.isin(CHOOSE)].quantile(0.9)
    print(f"High figure set on first 5 weeks: x {trial:.3f}")
    for t in CHECK:
        print(f"  week after {t:%d %b}: demand stayed under it for {(ratio[today == t] <= trial).mean():.0%} of pairs (target 90%)")

    high = ratio.quantile(0.9)  # final version uses all 8 weeks
    print(f"High figure used now: likely x {high:.3f}\n")

    table, _ = load_demand()
    daily = METHODS[CHOSEN](table)
    out = daily.rename_axis(index="Date").stack(SERIES, future_stack=True).rename("likely").reset_index()
    out["high"] = out["likely"] * high
    assert len(out) == 210 and out["likely"].gt(0).all()
    out.round(2).to_csv(RESULTS / "forecast_daily.csv", index=False)

    week = out.groupby(SERIES)[["likely", "high"]].sum()
    week["last 7 days"] = table.iloc[-7:].sum()
    week.round(1).to_csv(RESULTS / "forecast_week.csv")
    print(f"{daily.index[0]:%d %b} to {daily.index[-1]:%d %b}, units per product:")
    print(week.groupby("Product_ID").sum().round(0).astype(int).to_string())
    print(week.loc["P101"].round(0).astype(int).to_string())
