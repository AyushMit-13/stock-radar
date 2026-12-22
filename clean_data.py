"""Clean the raw data. Raw files are never changed; results go to data/clean/."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent / "data"
OUT = RAW / "clean"
SERIES = ["Product_ID", "Warehouse_ID"]


def clean_demand():
    df = pd.read_csv(RAW / "demand_inventory.csv", parse_dates=["Date"])
    df = df.sort_values(SERIES + ["Date"]).reset_index(drop=True)

    # A stockout day is one where stock could not cover all the orders.
    df["is_stockout"] = df["Notes"].fillna("").str.startswith("Stockout")
    missing = df["Customer_Orders"].isna()

    df["demand"] = df["Customer_Orders"]
    df["demand_source"] = "recorded"

    # Normal day: every order was filled, so units sold equals orders.
    normal = missing & ~df["is_stockout"]
    df.loc[normal, "demand"] = df["Units_Sold"]
    df.loc[normal, "demand_source"] = "filled from sales"

    # Stockout day: sales are too low, so use the average of the previous 7 days.
    stockout = missing & df["is_stockout"]
    previous_week = df.groupby(SERIES)["demand"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df.loc[stockout, "demand"] = previous_week.round()
    df.loc[stockout, "demand_source"] = "estimated"

    # Work out missing receipts from the stock balance. The original column stays blank (DOC-014).
    no_receipt = df["Units_Received"].isna()
    df["receipt_calculated"] = (df["Closing_Stock"] - df["Opening_Stock"] + df["Units_Sold"]).where(no_receipt)

    # Checks: stop if any rule we rely on does not hold.
    recorded = ~missing & ~df["is_stockout"]
    assert (df.loc[recorded, "Units_Sold"] == df.loc[recorded, "Customer_Orders"]).all()
    assert df["demand"].notna().all()
    assert (df.loc[~missing, "demand"] == df.loc[~missing, "Customer_Orders"]).all()
    assert (df["demand"] >= df["Units_Sold"]).all()
    assert (df["receipt_calculated"].dropna() >= 0).all()
    assert not df.duplicated(SERIES + ["Date"]).any()
    return df


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)

    demand = clean_demand()
    demand.to_csv(OUT / "demand.csv", index=False)
    print(f"Demand: {len(demand)} rows, {demand['is_stockout'].sum()} stockout rows")
    print(demand["demand_source"].value_counts().to_string())
    print(f"Receipts calculated: {demand['receipt_calculated'].notna().sum()}")
