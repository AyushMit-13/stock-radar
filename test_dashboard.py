"""Open every screen, use the filters, and check the dashboard agrees with the saved results."""
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import dashboard_data as data
from compare_forecasts import RESULTS
from forecast import SERIES

s = data.scenario(0)
saved = pd.read_csv(RESULTS / "shortages.csv").set_index(SERIES)["short_likely"]
assert np.allclose(s["pairs"]["short_likely"].sort_index(), saved.sort_index(), atol=.01)
assert len(s["actions"]) == len(pd.read_csv(RESULTS / "recommendations.csv"))
for pair, x in s["pairs"].iterrows():  # the daily chart adds up to the headline number
    assert abs(data.by_day(s, pair, False)["Short"].sum() - x["short_likely"]) <= .5
    assert abs(data.by_day(s, pair, True)["Short"].sum() - x["short_with_deliveries"]) <= .5
assert data.scenario(40)["pairs"]["short_likely"].sum() > s["pairs"]["short_likely"].sum()

app = AppTest.from_file("dashboard.py", default_timeout=60).run()
for screen in app.sidebar.radio[0].options:
    app.sidebar.radio[0].set_value(screen).run()
    assert not app.exception, (screen, app.exception)
    app.sidebar.multiselect[0].set_value(["P101"]).run()  # a product with no shortage
    assert not app.exception, (screen, "P101 only", app.exception)
    app.sidebar.slider[0].set_value(40).run()
    assert not app.exception, (screen, "+40%", app.exception)
    app.sidebar.slider[0].set_value(-20)
    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception, (screen, "-20%", app.exception)
    app.sidebar.slider[0].set_value(0).run()
    if app.button:  # the planner brief, written without AI
        app.button[0].click().run()
        assert not app.exception and any("P108 is most at risk" in m.value for m in app.markdown)
    print("OK:", screen)
print("All dashboard checks passed.")
