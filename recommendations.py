"""Suggest actions for each shortage using simple rules. It only suggests; a person decides (DOC-017)."""
import math

import pandas as pd

from compare_forecasts import RESULTS
from forecast import DAYS, SERIES
from shortage_check import run_down, stock_on
from supplier_check import load_orders

RESERVE_DAYS = 14   # our assumption: a sending warehouse keeps this many days of high demand
TRANSFER_DAYS = 5   # DOC-001
DEADLINE = pd.Timestamp("2026-10-04")  # P101 priority order: 7 days after the 27 Sep memo (DOC-012)
DONOR_RULE = {"WH-NORTH": "DOC-007", "WH-WEST": "DOC-020"}  # check local commitments before sending


def load():
    forecast = pd.read_csv(RESULTS / "forecast_daily.csv", parse_dates=["Date"])
    today = forecast["Date"].min() - pd.Timedelta(days=1)
    pairs = pd.read_csv(RESULTS / "shortages.csv", parse_dates=["runs_out_on"]).set_index(SERIES)
    pairs["stock"] = stock_on(today)
    pairs["short_with_deliveries"] = pd.read_csv(RESULTS / "shortages_with_deliveries.csv").set_index(SERIES)["short_with_deliveries"]
    waiting = pd.read_csv(RESULTS / "undelivered_orders.csv", parse_dates=["Promised_Date", "expected_date"])
    return forecast, today, pairs, waiting


def priority(row):
    if row["rating"] == "High":
        return "Act now" if row["short_with_deliveries"] > 0.5 else "Confirm delivery"
    return "Watch"


def spare_units(pairs):
    """What each safe (Low) warehouse can send after keeping its reserve."""
    reserve = pairs["high_demand"] / DAYS * RESERVE_DAYS
    return (pairs["stock"] - reserve).clip(lower=0).where(pairs["rating"] == "Low", 0).apply(math.floor)


def plan_transfers(forecast, pairs):
    """Share spare stock out: most urgent first. Only count orders that a transfer can still save."""
    spare, plan = spare_units(pairs), []
    need = pairs[pairs["rating"] == "High"].copy()
    need["order"] = need.apply(priority, axis=1).map({"Act now": 0, "Confirm delivery": 1})
    for pair, row in need.sort_values(["order", "runs_out_on", "short_likely"], ascending=[True, True, False]).iterrows():
        demand = forecast.set_index(SERIES).loc[[pair]].sort_values("Date")["likely"].to_numpy()
        missed_before = run_down(row["stock"], demand[:TRANSFER_DAYS - 1])[0]  # days 1-4, before it lands
        still_needed = math.ceil(run_down(row["stock"], demand)[0] - missed_before)
        donors = spare[spare.index.get_level_values(0) == pair[0]].drop(pair).sort_values(ascending=False)
        for donor, units in donors.items():
            send = min(units, still_needed)
            if send > 0:
                plan.append({"Product_ID": pair[0], "from": donor[1], "to": pair[1], "units": send})
                spare[donor] -= send
                still_needed -= send
    return pd.DataFrame(plan, columns=["Product_ID", "from", "to", "units"])


def fast_deliveries(orders, product):
    """Past deliveries of this product that arrived within 7 days of ordering."""
    d = orders[(orders["Product_ID"] == product) & orders["is_delivered"]]
    days = (d["Actual_Delivery_Date"] - d["Order_Date"]).dt.days
    return int((days <= DAYS).sum()), len(days)


def recommend(forecast, today, pairs, waiting, orders):
    transfers, lands, rows = plan_transfers(forecast, pairs), today + pd.Timedelta(days=TRANSFER_DAYS), []
    for pair, row in pairs[pairs["rating"] != "Low"].iterrows():
        product, warehouse = pair
        level, left = priority(row), row["short_likely"]

        def add(action, detail, units, in_time, approval, source):
            rows.append({**dict(zip(SERIES, pair)), "priority": level, "short_likely": row["short_likely"],
                         "runs_out_on": row["runs_out_on"], "action": action, "detail": detail, "units": units,
                         "in_time": in_time, "approval": approval, "source": source})

        for t in transfers[(transfers["Product_ID"] == product) & (transfers["to"] == warehouse)].itertuples(index=False):
            origin = t[1]
            left -= t.units
            sources = ["DOC-001"] + ([DONOR_RULE[origin]] if origin in DONOR_RULE else [])
            detail = f"Send {t.units} from {origin}; lands {lands:%a %d %b} if sent {today:%d %b}. Check {origin}'s own commitments first."
            if warehouse == "WH-SOUTH" and lands.day_of_week >= 5:
                detail += " Arrange the weekend arrival in advance."
                sources.append("DOC-008")
            if level == "Confirm delivery":
                detail += " Backup in case the expected delivery slips."
            add("Transfer stock", detail, t.units, "Yes" if lands <= row["runs_out_on"] else "Partly: lands after stock runs out",
                "Logistics manager if urgent", ", ".join(sources))

        for o in waiting[(waiting["Product_ID"] == product) & (waiting["Warehouse_ID"] == warehouse)].itertuples():
            add("Chase order", f"Ask {o.Supplier_ID} for a firm date on {o.PO_ID} ({o.Ordered_Units} units, promised {o.Promised_Date:%d %b}; {o.reason}).",
                o.Ordered_Units, "Likely" if o.verdict == "Likely" else "Unknown until confirmed" if o.verdict == "Doubtful" else "No",
                "None needed", "Supplier orders data")

        if level == "Act now" and left > 0.5:
            if left == row["short_likely"]:  # a transfer, where possible, already saves all that can be saved
                fast, total = fast_deliveries(orders, product)
                add("Consider buying more", f"A long shot for this week: {fast} of {total} past {product} deliveries came within 7 days of ordering. Check supplier approval, cost and delivery first.",
                    math.ceil(left), "Not assured", "Procurement; authorized person if premium", "DOC-003, DOC-017")
            add("Escalate", f"Report {product} at {warehouse}: about {left:.0f} units still uncovered (forecast estimate, before uncertain deliveries).",
                math.ceil(left), "Do today", "Planning team", "DOC-009")
        if level == "Watch":
            add("Monitor", f"Runs short only if demand is high (up to {row['short_high']:.0f} units). Check stock daily.", 0, "Yes", "None needed", "Forecast")
    return pd.DataFrame(rows), transfers


def p101_options(pairs, orders, today):
    """The priority order's size is not in the data, so show the largest order each option can cover."""
    p = pairs.loc["P101"]
    ship = (p["stock"] - p["high_demand"]).clip(lower=0).apply(math.floor)  # after next week's high demand
    lands = today + pd.Timedelta(days=TRANSFER_DAYS)
    price = orders[(orders["Product_ID"] == "P101") & (orders["Supplier_ID"] != "S206")]["Unit_Cost_INR"].median()
    rows = [{"option": f"Ship from {w}", "covers_up_to": ship[w], "timing": "Stock is already there",
             "extra_cost": "None known", "source": DONOR_RULE.get(w, "DOC-002")} for w in ship.sort_values(ascending=False).index]
    rows.append({"option": "Transfer from WH-NORTH", "covers_up_to": spare_units(pairs)[("P101", "WH-NORTH")],
                 "timing": f"Lands {lands:%d %b}; deadline {DEADLINE:%d %b}", "extra_cost": "Not in the data", "source": "DOC-001, DOC-007"})
    first, final = today + pd.Timedelta(days=4), today + pd.Timedelta(days=9)
    rows.append({"option": "Buy from S206", "covers_up_to": "Not confirmed", "timing": f"{first:%d %b} to {final:%d %b}; may miss the deadline",
                 "extra_cost": f"25%, about INR {price * .25:.0f} a unit", "source": "DOC-006, DOC-017, DOC-019"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    forecast, today, pairs, waiting = load()
    orders = load_orders()
    actions, transfers = recommend(forecast, today, pairs, waiting, orders)
    actions["order"] = actions["priority"].map({"Act now": 0, "Confirm delivery": 1, "Watch": 2})
    actions = actions.sort_values(["order", "short_likely"], ascending=[True, False], kind="stable").drop(columns="order")
    actions.to_csv(RESULTS / "recommendations.csv", index=False)
    transfers.to_csv(RESULTS / "transfers.csv", index=False)
    options = p101_options(pairs, orders, today)
    options.to_csv(RESULTS / "p101_options.csv", index=False)

    print(actions.drop_duplicates(SERIES)["priority"].value_counts().to_string(), "\n")
    print(actions["action"].value_counts().to_string(), "\n")
    print(transfers.to_string(index=False), "\n")
    print(options.to_string(index=False))
