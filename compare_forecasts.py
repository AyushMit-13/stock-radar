"""Compare all forecasting methods on past weeks, using only data known at the time."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

from forecast import CHOSEN, METHODS, SERIES, load_demand

RESULTS = Path(__file__).parent / "results"
# Each date is "today"; the test is the 7 days after it.
CHOOSE = list(pd.date_range("2026-08-03", periods=5, freq="7D"))  # used to compare methods
CHECK = list(pd.date_range("2026-09-07", periods=3, freq="7D"))   # later weeks, to see if the ranking holds


def run(name, today, table, recorded):
    predicted = METHODS[name](table.loc[:today])
    out = pd.DataFrame({
        "forecast": predicted.stack(SERIES, future_stack=True),
        "actual": table.loc[predicted.index].stack(SERIES, future_stack=True),
        "recorded": recorded.loc[predicted.index].stack(SERIES, future_stack=True)}).reset_index(names=["Date", *SERIES])
    return out.assign(method=name, today=today)


def score(df):
    """WAPE = total error / total demand. Bias below zero means forecasts were too low."""
    error = df["forecast"] - df["actual"]
    week = df.groupby(["today", *SERIES])[["forecast", "actual"]].sum()
    return pd.Series({
        "daily WAPE %": 100 * error.abs().sum() / df["actual"].sum(),
        "7-day WAPE %": 100 * (week["forecast"] - week["actual"]).abs().sum() / week["actual"].sum(),
        "bias %": 100 * error.sum() / df["actual"].sum()})


def scores(df):
    return pd.DataFrame({m: score(df[df["method"] == m]) for m in METHODS}).T


def chart(table):
    t = table.sort_values("choose: daily WAPE %", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, sharex=True)
    for ax, part, title in zip(axes, ["choose", "check"], ["First 5 test weeks", "Last 3 test weeks"]):
        values = t[f"{part}: daily WAPE %"]
        ax.barh(t.index, values, height=0.6, color=["#c2541b" if m == CHOSEN else "#cbb994" for m in t.index])
        for i, v in enumerate(values):
            ax.text(v + 0.2, i, f"{v:.1f}%", va="center", color="#3b332c", fontsize=9)
        ax.set_title(title, loc="left", fontsize=10, color="#3b332c")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(0, t.filter(like="daily").max().max() * 1.15)
    fig.suptitle("Daily forecast error by method (WAPE, lower is better)", x=0.01, ha="left", color="#3b332c")
    fig.tight_layout()
    fig.savefig(RESULTS / "forecast_comparison.png", dpi=160)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    table, recorded = load_demand()
    jobs = [(m, t) for m in METHODS for t in CHOOSE + CHECK]
    bt = pd.concat(Parallel(n_jobs=6)(delayed(run)(m, t, table, recorded) for m, t in jobs), ignore_index=True)
    bt = bt[bt["recorded"]].drop(columns="recorded")  # do not score against our own estimates
    bt.to_csv(RESULTS / "backtest.csv", index=False)

    result = pd.concat([scores(bt[bt["today"].isin(CHOOSE)]).add_prefix("choose: "),
                        scores(bt[bt["today"].isin(CHECK)]).add_prefix("check: ")], axis=1)
    result.index.name = "method"
    winner = result["choose: daily WAPE %"].idxmin()
    result.round(2).to_csv(RESULTS / "forecast_comparison.csv")
    chart(result)
    print(result.round(1).to_string())
    print("\nLowest error on the 5 choosing weeks:", winner)
    print("Method we use:", CHOSEN)
