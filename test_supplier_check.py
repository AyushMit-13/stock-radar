"""Do the delivery verdicts hold up in past weeks, and do they improve the shortage warnings?"""
import pandas as pd

from compare_forecasts import CHECK, CHOOSE, RESULTS
from forecast import CHOSEN, CLEAN, METHODS, SERIES, load_demand
from shortage_check import check, run_down, stock_on
from supplier_check import arrivals, judge, load_orders, scorecard

# Worked out by hand: 10 left on day 1, 60 arrive on day 3, so days 1-2 miss 50 and days 5-7 miss 90.
assert run_down(10, [30] * 7, [0, 0, 60, 0, 0, 0, 0]) == (140, 1)

if __name__ == "__main__":
    table, _ = load_demand()
    actual = pd.read_csv(CLEAN / "demand.csv", parse_dates=["Date"])
    orders = load_orders()
    judged_all, rows = [], []
    for today in CHOOSE + CHECK:
        # Orders placed by then and not yet arrived. Past "unconfirmed" labels are unknown, so treat all as open.
        waiting = orders[(orders["Order_Date"] <= today) & ~(orders["Actual_Delivery_Date"] <= today)].assign(Delivery_Status="Open")
        j = judge(waiting, scorecard(orders, today), today)
        end = today + pd.Timedelta(days=7)
        judged_all.append(j.assign(arrived_in_week=j["Actual_Delivery_Date"] <= end,
                                   by_expected=j["Actual_Delivery_Date"] <= j["expected_date"]))
        daily = METHODS[CHOSEN](table.loc[:today]).rename_axis(index="Date")
        f = daily.stack(SERIES, future_stack=True).rename("likely").reset_index().assign(high=lambda x: x["likely"])
        week = actual[actual["Date"].between(today + pd.Timedelta(days=1), end)]
        r = check(stock_on(today), f)[[*SERIES, "rating"]].merge(
            check(stock_on(today), f, arrivals(j))[[*SERIES, "rating"]], on=SERIES, suffixes=("_none", "_likely"))
        rows.append(r.merge(week.groupby(SERIES)["is_stockout"].any().rename("ran_out").reset_index(), on=SERIES))
    j, r = pd.concat(judged_all), pd.concat(rows)
    print("Orders waiting in past weeks, by verdict:")
    print(j.groupby("verdict").agg(orders=("PO_ID", "size"), arrived_in_week=("arrived_in_week", "mean"),
                                   arrived_by_expected_date=("by_expected", "mean")).round(2).to_string())
    out = {}
    for name, col in {"No deliveries counted": "rating_none", "Likely deliveries counted": "rating_likely"}.items():
        w = r[col] == "High"
        out[name] = {"warnings": w.sum(), "came true": (w & r["ran_out"]).sum(),
                     "false alarms": (w & ~r["ran_out"]).sum(), "missed stockouts": (~w & r["ran_out"]).sum()}
    out = pd.DataFrame(out).T
    out.to_csv(RESULTS / "supplier_test.csv")
    print("\nShortage warnings:"); print(out.to_string())
