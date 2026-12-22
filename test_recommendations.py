"""Check that the suggested plan is safe and that it helps."""
import re

import pandas as pd

from forecast import CLEAN, DAYS, SERIES
from recommendations import RESERVE_DAYS, TRANSFER_DAYS, load, recommend, spare_units
from shortage_check import run_down
from supplier_check import load_orders

forecast, today, pairs, waiting = load()
actions, transfers = recommend(forecast, today, pairs, waiting, load_orders())

# 1. No sender goes below its reserve or gives away more than it can spare.
sent = transfers.rename(columns={"from": "Warehouse_ID"}).groupby(SERIES)["units"].sum()
for pair, units in sent.items():
    assert pairs.loc[pair, "rating"] == "Low"
    assert pairs.loc[pair, "stock"] - units >= pairs.loc[pair, "high_demand"] / DAYS * RESERVE_DAYS - 1e-6

# 2. Replaying the week with the transfers cuts each shortage by the units sent, give or take one.
saved = 0
for t in transfers.rename(columns={"to": "Warehouse_ID"}).groupby(SERIES)["units"].sum().items():
    pair, units = t
    demand = forecast.set_index(SERIES).loc[[pair]].sort_values("Date")["likely"].to_numpy()
    before = run_down(pairs.loc[pair, "stock"], demand)[0]
    after = run_down(pairs.loc[pair, "stock"], demand, [units if d == TRANSFER_DAYS else 0 for d in range(1, DAYS + 1)])[0]
    assert abs((before - after) - units) <= 1, (pair, before, after, units)
    saved += before - after
    print(f"{pair[0]} {pair[1]}: short {before:.0f} -> {after:.0f}")

# 3. Every High or Medium pair has an action, and every cited document is current.
assert set(actions.set_index(SERIES).index) == set(pairs[pairs["rating"] != "Low"].index)
current = set(pd.read_csv(CLEAN / "documents.csv")["Document_ID"])
assert set(re.findall(r"DOC-\d{3}", " ".join(actions["source"]))) <= current
print(f"All checks passed. Transfers save about {saved:.0f} units.")
