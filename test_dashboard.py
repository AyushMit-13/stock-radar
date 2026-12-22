"""Open every screen, use the filters, and check the dashboard agrees with the saved results."""
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

import dashboard_data as data
import planner_answer as pa
from compare_forecasts import RESULTS
from forecast import SERIES

s = data.scenario(0)
saved = pd.read_csv(RESULTS / "shortages.csv").set_index(SERIES)["short_likely"]
assert np.allclose(s["pairs"]["short_likely"].sort_index(), saved.sort_index(), atol=.01)
assert len(s["actions"]) == len(pd.read_csv(RESULTS / "recommendations.csv"))
for pair, x in s["pairs"].iterrows():  # the charts add up to the saved shortages
    d = data.by_day(s, pair).drop(columns="Date")
    assert (d >= -1e-6).all().all() and abs(d.sum().sum() - x["likely_demand"]) < .01
    assert abs(x["likely_demand"] - d["Stock"].sum() - x["short_likely"]) <= .5
    assert abs(d[["Transfers", "Still short"]].sum().sum() - x["short_with_deliveries"]) <= .5
assert data.scenario(40)["pairs"]["short_likely"].sum() > s["pairs"]["short_likely"].sum()

headings = set()
PAGES = ["", "overview", "demand-forecast", "shortages", "suppliers"]  # "" is the home page
for page in PAGES:
    app = AppTest.from_file("dashboard.py", default_timeout=60)
    app._page_hash = calc_hash(page)  # open this page, as clicking the menu does
    app.run()
    assert not app.exception, (page, app.exception)
    headings.add(app.header[0].value)
    for product, change in [(["P101"], 0), (["P101"], 40), ([], -20), ([], 0)]:  # P101 has no shortage
        app.sidebar.multiselect[0].set_value(product)
        app.sidebar.slider[0].set_value(change).run()
        assert not app.exception, (page, product, change, app.exception)
    if page == "":
        assert app.header[0].value == "Action plan"
        assert not app.selectbox, "the AI choice should not be shown"
        app.text_input[0].set_value("Can the south warehouse receive goods on a Saturday?").run()
        assert not app.exception and any("DOC-008" in m.value for m in app.markdown)
        assert any("P108" in m.value and "Short answer" in m.value for m in app.markdown)
        # Fake AIs, so the test calls no real service and saves nothing.
        kept, pa.save = [], lambda used, text: kept.append(used)
        pa.answer = lambda ai: ("claude", "new text", [], "")
        app.button[0].click().run()
        assert kept == ["claude"] and not app.warning and not app.exception
        pa.answer = lambda ai: ("template", "template text", ["no key found"], "")
        app.button[0].click().run()
        assert kept == ["claude"] and app.warning and any("no key found" in x.value for x in app.text)
        assert any("Short answer" in m.value for m in app.markdown) and not any("template text" in m.value for m in app.markdown)
    print("OK:", app.header[0].value)
assert len(headings) == len(PAGES), "some pages did not open"
print("All dashboard checks passed.")
