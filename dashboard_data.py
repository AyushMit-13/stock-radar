"""Work out everything the dashboard shows. The same functions as the scripts, rerun for a demand change."""
import pandas as pd

from compare_forecasts import RESULTS
from forecast import CLEAN, SERIES
from recommendations import p101_options, recommend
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


def by_day(s, pair, count_deliveries):
    """Each day: stock, arrivals, demand, and how much of it is covered or short."""
    stock, rows = float(s["pairs"].loc[pair, "stock"]), []
    for r in s["forecast"].set_index(SERIES).loc[[pair]].sort_values("Date").itertuples():
        arriving = s["coming"].get((*pair, r.Date), 0) if count_deliveries else 0
        covered = min(stock + arriving, r.likely)
        rows.append({"Date": r.Date, "Stock at start": stock, "Arriving": arriving, "Demand": r.likely,
                     "Covered": covered, "Short": r.likely - covered})
        stock += arriving - covered
    return pd.DataFrame(rows)


def history():
    return pd.read_csv(CLEAN / "demand.csv", parse_dates=["Date"])


def documents():
    return pd.read_csv(CLEAN / "documents.csv", parse_dates=["Effective_Date"])


def accuracy():
    return pd.read_csv(RESULTS / "forecast_comparison.csv")
