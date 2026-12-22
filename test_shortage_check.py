"""Would the shortage warnings have come true in the 8 past test weeks?"""
import pandas as pd

from compare_forecasts import CHECK, CHOOSE, RESULTS
from forecast import CHOSEN, CLEAN, METHODS, SERIES, load_demand
from predict_next_week import past_ratios
from shortage_check import check, run_down, stock_on

# Small cases worked out by hand.
assert run_down(100, [30] * 7) == (110, 4)
assert run_down(0, [10] * 7) == (70, 1)
assert run_down(500, [30] * 7) == (0, None)


def summary(rows, warned):
    caught = (warned & rows["ran_out"]).sum()
    return {"warnings": warned.sum(), "came true": caught, "false alarms": warned.sum() - caught,
            "real stockouts": rows["ran_out"].sum(), "missed": rows["ran_out"].sum() - caught}


if __name__ == "__main__":
    table, _ = load_demand()
    actual = pd.read_csv(CLEAN / "demand.csv", parse_dates=["Date"])
    ratio = past_ratios()
    # The high figure comes from the first 5 weeks only, so the last 3 are a fair test of it.
    high = ratio[ratio.index.get_level_values("today").isin(CHOOSE)].quantile(0.9)

    weeks = []
    for today in CHOOSE + CHECK:
        daily = METHODS[CHOSEN](table.loc[:today]).rename_axis(index="Date")
        f = daily.stack(SERIES, future_stack=True).rename("likely").reset_index()
        f["high"] = f["likely"] * high
        result = check(stock_on(today), f)
        week = actual[actual["Date"].between(f["Date"].min(), f["Date"].max())]
        ran_out = week.groupby(SERIES)["is_stockout"].any().rename("ran_out").reset_index()
        weeks.append(result.merge(ran_out, on=SERIES).assign(today=today))
    rows = pd.concat(weeks, ignore_index=True)
    rows.round(1).to_csv(RESULTS / "shortage_test.csv", index=False)

    out = pd.DataFrame({"High": summary(rows, rows["rating"] == "High"),
                        "High or Medium": summary(rows, rows["rating"] != "Low"),
                        "Simple check: stock already zero": summary(rows, rows["stock"] == 0)}).T
    print(f"{len(rows)} cases (30 pairs x 8 weeks)")
    print(out.to_string())
    late = rows[rows["today"].isin(CHECK)]
    print("\nLast 3 weeks only:")
    print(pd.DataFrame({"High": summary(late, late["rating"] == "High"),
                        "High or Medium": summary(late, late["rating"] != "Low")}).T.to_string())
    print("\nCame true, by rating:")
    print(rows.groupby("rating")["ran_out"].agg(["size", "sum"]).to_string())
