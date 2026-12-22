"""Work out everything the dashboard shows. The same functions as the scripts, rerun for a demand change."""
import pandas as pd

from compare_forecasts import RESULTS
from forecast import CLEAN, SERIES
from recommendations import TRANSFER_DAYS, p101_options, recommend
from shortage_check import check, stock_on
from supplier_check import NOTICE, arrivals, judge, load_orders, scorecard


def scenario(change=0):
    """`change` is extra demand in percent, on top of the forecast."""
    forecast = pd.read_csv(RESULTS / "forecast_daily.csv", parse_dates=["Date"])
    forecast[["likely", "high"]] *= 1 + change / 100
    today = forecast["Date"].min() - pd.Timedelta(days=1)
    orders = load_orders()
    card = scorecard(orders, today)
    waiting = judge(orders[~orders["is_delivered"]], card, today, NOTICE)
    coming = arrivals(waiting)
    pairs = check(stock_on(today), forecast).set_index(SERIES)
    pairs["short_with_deliveries"] = check(stock_on(today), forecast, coming).set_index(SERIES)["short_likely"]
    actions, transfers = recommend(forecast, today, pairs, waiting, orders)
    return {"today": today, "forecast": forecast, "pairs": pairs, "card": card, "waiting": waiting, "coming": coming,
            "actions": actions, "transfers": transfers, "p101": p101_options(pairs, orders, today)}


def covered_each_day(stock, demand, arriving):
    out = []
    for wanted, new in zip(demand, arriving):
        stock += new
        out.append(min(stock, wanted))
        stock -= out[-1]
    return pd.Series(out)


def by_day(s, pair):
    """Each day's demand, split by what could cover it: stock, then likely deliveries, then transfers."""
    days = s["forecast"].set_index(SERIES).loc[[pair]].sort_values("Date").reset_index(drop=True)
    t = s["transfers"]
    sent = t.loc[(t["Product_ID"] == pair[0]) & (t["to"] == pair[1]), "units"].sum()
    lands = s["today"] + pd.Timedelta(days=TRANSFER_DAYS)
    none = [0] * len(days)
    likely = [s["coming"].get((*pair, x), 0) for x in days["Date"]]
    both = [n + (sent if x == lands else 0) for n, x in zip(likely, days["Date"])]
    a, b, c = [covered_each_day(float(s["pairs"].loc[pair, "stock"]), days["likely"], x) for x in (none, likely, both)]
    return pd.DataFrame({"Date": days["Date"], "Stock": a, "Likely deliveries": b - a, "Transfers": c - b, "Still short": days["likely"] - c})


def coverage(s):
    """The week's total for every pair that runs short."""
    short = s["pairs"][s["pairs"]["short_likely"] > 0].index
    rows = [{**dict(zip(SERIES, p)), **by_day(s, p).drop(columns="Date").sum()} for p in short]
    return pd.DataFrame(rows, columns=[*SERIES, "Stock", "Likely deliveries", "Transfers", "Still short"])


def history():
    return pd.read_csv(CLEAN / "demand.csv", parse_dates=["Date"])


def documents():
    return pd.read_csv(CLEAN / "documents.csv", parse_dates=["Effective_Date"])


def accuracy():
    return pd.read_csv(RESULTS / "forecast_comparison.csv")
