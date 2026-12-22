"""Will the stock already ordered arrive in time to prevent the shortages?"""
import numpy as np
import pandas as pd

from compare_forecasts import RESULTS
from forecast import CLEAN, DAYS, SERIES
from shortage_check import check, stock_on

CAUTION = 0.8  # use a delay that covers 80% of a supplier's past deliveries
# DOC-004: S201 says P101 may be 8 to 12 days late. We plan for the worst case, 12.
NOTICE = {"Supplier_ID": "S201", "Product_ID": "P101", "days": 12}


def load_orders():
    return pd.read_csv(CLEAN / "deliveries.csv", parse_dates=["Order_Date", "Promised_Date", "Actual_Delivery_Date"])


def scorecard(orders, today):
    """Supplier history, using only deliveries that had arrived by `today`."""
    done = orders[orders["Actual_Delivery_Date"] <= today]
    return done.groupby("Supplier_ID").agg(
        deliveries=("PO_ID", "size"),
        late_share=("days_late", lambda s: (s > 0).mean()),
        average_days_late=("days_late", "mean"),
        planning_delay=("days_late", lambda s: np.ceil(s.quantile(CAUTION))),
        fill_rate=("fill_rate", "mean"))


def judge(waiting, card, today, notice=None):
    """Give each undelivered order an expected date and a verdict: likely, doubtful or too late."""
    w = waiting.copy()
    delay = w["Supplier_ID"].map(card["planning_delay"])
    if notice:
        hit = (w["Supplier_ID"] == notice["Supplier_ID"]) & (w["Product_ID"] == notice["Product_ID"])
        delay = delay.mask(hit, notice["days"])
    w["expected_date"] = w["Promised_Date"] + pd.to_timedelta(delay, unit="D")
    w["expected_units"] = (w["Ordered_Units"] * w["Supplier_ID"].map(card["fill_rate"])).round()

    unconfirmed = w["Delivery_Status"] == "Unconfirmed"
    overdue = w["Promised_Date"] < today
    late = w["expected_date"] > today + pd.Timedelta(days=DAYS)
    w["verdict"] = np.select([unconfirmed | overdue, late], ["Doubtful", "Too late"], "Likely")
    w["reason"] = np.select([unconfirmed, overdue, late],
                            ["supplier has not confirmed it", "past its promised date, no new date",
                             "expected after the 7 days"], "expected within the 7 days")
    return w


def arrivals(judged):
    """Units expected per pair and date, counting only likely orders."""
    return judged[judged["verdict"] == "Likely"].groupby([*SERIES, "expected_date"])["expected_units"].sum()


if __name__ == "__main__":
    forecast = pd.read_csv(RESULTS / "forecast_daily.csv", parse_dates=["Date"])
    today = forecast["Date"].min() - pd.Timedelta(days=1)
    orders = load_orders()
    card = scorecard(orders, today)
    judged = judge(orders[~orders["is_delivered"]], card, today, NOTICE)
    assert len(judged) == 29

    before = check(stock_on(today), forecast).set_index(SERIES)
    after = check(stock_on(today), forecast, arrivals(judged)).set_index(SERIES)
    both = before[["stock", "likely_demand", "short_likely", "rating"]].assign(
        expected_units=arrivals(judged).groupby(SERIES).sum(),
        short_with_deliveries=after["short_likely"], rating_with_deliveries=after["rating"],
        runs_out_with_deliveries=after["runs_out_on"]).fillna({"expected_units": 0})
    assert (both["short_with_deliveries"] <= both["short_likely"] + 1e-6).all()

    card.round(3).to_csv(RESULTS / "supplier_scorecard.csv")
    judged[["PO_ID", "Supplier_ID", *SERIES, "Ordered_Units", "Promised_Date", "Delivery_Status",
            "expected_date", "expected_units", "verdict", "reason"]].to_csv(RESULTS / "undelivered_orders.csv", index=False)
    both.sort_values("short_with_deliveries", ascending=False).round(3).to_csv(RESULTS / "shortages_with_deliveries.csv")

    print(card.round(2).to_string(), "\n")
    print(judged["verdict"].value_counts().to_string(), "\n")
    print(judged[["PO_ID", "Supplier_ID", *SERIES, "Promised_Date", "expected_date", "expected_units", "verdict", "reason"]].sort_values(["verdict", "Product_ID"]).to_string(index=False), "\n")
    print(both[both["expected_units"] > 0].round(0).to_string(), "\n")
    print(both.groupby("Product_ID")[["short_likely", "expected_units", "short_with_deliveries"]].sum().round(0).to_string())
    print(both["rating_with_deliveries"].value_counts().to_string())
