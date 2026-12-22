"""Stock Radar, the planner dashboard. Run: .venv/bin/python -m streamlit run dashboard.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dashboard_data as data
from forecast import CHOSEN, SERIES

INK, ACCENT, SAND, GRID = "#2b2119", "#a8481a", "#dcc7aa", "#e9e0d6"
RISK = {"Low": "#dde6d3", "Medium": "#f0bf5a", "High": "#b8321f"}  # red, amber, green only for risk

st.set_page_config(page_title="Stock Radar", layout="wide")
scenario = st.cache_data(data.scenario)
history, documents, accuracy = map(st.cache_data, (data.history, data.documents, data.accuracy))


@st.cache_resource(show_spinner="Loading the document search…")
def searcher():
    from document_search import DocumentSearch
    return DocumentSearch()


def show(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=14), legend=dict(orientation="h", y=1.12, x=0), hoverlabel=dict(font_size=14))
    fig.update_xaxes(automargin=True, ticks="", zeroline=False)
    fig.update_yaxes(automargin=True, ticks="", ticksuffix=" ", zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, theme=None)


def table(df, **config):
    st.dataframe(df, hide_index=True, width="stretch", column_config=config)


def pick(df):
    """Apply the sidebar filters."""
    return df[df["Product_ID"].isin(products) & df["Warehouse_ID"].isin(warehouses)]


DATE = st.column_config.DateColumn(format="D MMM")

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("Filters")
    all_products, all_warehouses = [sorted(scenario(0)["pairs"].index.get_level_values(i).unique()) for i in (0, 1)]
    products = st.multiselect("Products", all_products, placeholder="All products") or all_products
    warehouses = st.multiselect("Warehouses", all_warehouses, placeholder="All warehouses") or all_warehouses
    change = st.slider("What if demand changes?", -20, 50, 0, 5, format="%d%%", help="Added on top of the forecast. P101's recent surge is already in the forecast.")

s = scenario(change)
pairs, today = pick(s["pairs"].reset_index()), s["today"]
last = s["forecast"]["Date"].max()


def command_center():
    st.header(f"Next 7 days: {today + pd.Timedelta(days=1):%d %b} to {last:%d %b}")
    high = pairs[pairs["rating"] == "High"]
    total = pairs.groupby("Product_ID")["short_likely"].sum()
    overdue = pick(s["waiting"]).query("Promised_Date < @today")
    a, b, c, d = st.columns(4)
    a.metric("High-risk locations", f"{len(high)} of {len(pairs)}", border=True)
    b.metric("Units short", f"{pairs['short_likely'].sum():,.0f}", help="Before any deliveries, because none is certain.", border=True)
    c.metric("Overdue orders", len(overdue), help="Supplier orders not arrived and past the promised date.", border=True)
    d.metric("Most at risk", total.idxmax() if total.max() > 0 else "None", border=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Where stock runs out")
        grid = pairs.pivot(index="Product_ID", columns="Warehouse_ID", values="rating")
        cells = pairs.set_index(SERIES)

        def label(p, w):
            x = cells.loc[(p, w)]
            return f"{x['short_likely']:.0f} short<br>from {x['runs_out_on']:%d %b}" if x["rating"] == "High" else "If demand<br>is high" if x["rating"] == "Medium" else "OK"
        fig = go.Figure(go.Heatmap(z=[[list(RISK).index(v) for v in row] for row in grid.to_numpy()], x=list(grid.columns), y=list(grid.index),
                                   zmin=0, zmax=2, showscale=False, xgap=3, ygap=3, hoverinfo="skip",
                                   colorscale=[[0, RISK["Low"]], [.5, RISK["Medium"]], [1, RISK["High"]]]))
        for p in grid.index:
            for w in grid.columns:
                fig.add_annotation(x=w, y=p, text=label(p, w), showarrow=False, font=dict(color="white" if grid.loc[p, w] == "High" else INK, size=13))
        fig.update_yaxes(range=[len(grid) - .5, -.5], showgrid=False)
        fig.update_xaxes(side="top", range=[-.5, len(grid.columns) - .5], showgrid=False)
        show(fig, 60 + 50 * len(grid))
    with right:
        st.subheader("Top alerts")
        for p, units in total[total > 0].sort_values(ascending=False).head(4).items():
            x = pairs[pairs["Product_ID"] == p]
            stock = x["stock"].sum()
            st.markdown(f"**{p}: about {units:,.0f} units short.** " + ("No stock in the selected warehouses." if stock == 0 else f"{stock:,.0f} in stock."))
        if "P101" in products:
            st.markdown("**P101: priority customer order due 4 Oct.** Its size is not in the data. S201 may be 8 to 12 days late [DOC-004].")
        if total.max() <= 0:
            st.write("No shortages expected for this selection.")

    st.subheader("Recommended actions")
    acts = pick(s["actions"])
    if acts.empty:
        st.write("No action needed for this selection.")
    else:
        level = st.segmented_control("Priority", list(acts["priority"].unique()), default=acts["priority"].iloc[0]) or acts["priority"].iloc[0]
        acts = acts[acts["priority"] == level]
        for n, p in enumerate(p for p in total.sort_values(ascending=False).index if p in set(acts["Product_ID"])):
            mine = acts[acts["Product_ID"] == p]
            with st.expander(f"**{p}**: {', '.join(mine['Warehouse_ID'].unique())}", expanded=n == 0):
                st.table(mine[["Warehouse_ID", "action", "detail", "in_time", "approval", "source"]].rename(columns={
                    "Warehouse_ID": "Warehouse", "action": "Action", "detail": "What to do", "in_time": "In time?", "approval": "Who approves", "source": "Source"}).set_index("Warehouse"))
        st.caption("These are suggestions. A person approves every action.")


def demand_forecast():
    st.header("Demand forecast")
    past = pick(history()).groupby("Date")["demand"].sum()
    f = pick(s["forecast"]).groupby("Date")[["likely", "high"]].sum()
    a, b, c = st.columns(3)
    a.metric("Likely demand, next 7 days", f"{f['likely'].sum():,.0f}", border=True)
    b.metric("High demand, next 7 days", f"{f['high'].sum():,.0f}", border=True)
    c.metric("Actual, last 7 days", f"{past.iloc[-7:].sum():,.0f}", border=True)
    recent = past.iloc[-42:]
    fig = go.Figure()
    fig.add_scatter(x=recent.index, y=recent, name="Past orders", line=dict(color=INK, width=2))
    fig.add_scatter(x=f.index, y=f["high"], mode="lines", name="High", line=dict(color=SAND, width=2), hovertemplate="%{y:.0f}")
    fig.add_scatter(x=f.index, y=f["likely"], mode="lines", name="Likely", line=dict(color=ACCENT, width=3), fill="tonexty", fillcolor="rgba(220,199,170,.4)", hovertemplate="%{y:.0f}")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(rangemode="tozero", gridcolor=GRID, title="Units a day")
    fig.update_xaxes(tickformat="%d %b", showgrid=False)
    show(fig, 380)
    st.caption("In past weeks, demand for a product in a warehouse stayed under the high figure 83 to 90% of the time. No method predicted P101's surge before it began.")

    st.subheader("How accurate is it?")
    t = accuracy().sort_values("check: daily WAPE %", ascending=False)
    fig = go.Figure(go.Bar(x=t["check: daily WAPE %"], y=t["method"], orientation="h", marker_color=[ACCENT if m == CHOSEN else SAND for m in t["method"]], width=.65,
                           text=[f"{v:.1f}%" for v in t["check: daily WAPE %"]], textposition="outside", hoverinfo="skip"))
    fig.update_xaxes(visible=False, range=[0, t["check: daily WAPE %"].max() * 1.12])
    show(fig, 320)
    st.caption(f"Average daily error in the last 3 test weeks; lower is better. We use {CHOSEN}, which is practically tied with the best methods.")


COVER = {"Stock": "#6b5642", "Likely deliveries": "#e0cfb4", "Transfers": "#b08d5e", "Still short": RISK["High"]}


def shortages():
    st.header("Shortages")
    c = pick(data.coverage(s))
    if c.empty:
        st.success("No shortages expected for this selection.")
    else:
        gap = c["Still short"] + c["Likely deliveries"] + c["Transfers"]
        a, b, d, e = st.columns(4)
        a.metric("Short next week", f"{gap.sum():,.0f}", border=True, help="Demand next week that today's stock cannot cover.")
        b.metric("Likely deliveries cover", f"{c['Likely deliveries'].sum():,.0f}", border=True, help="Only if suppliers deliver when we expect.")
        d.metric("Transfers cover", f"{c['Transfers'].sum():,.0f}", border=True, help="Extra units saved after likely deliveries.")
        e.metric("Still need to find", f"{c['Still short'].sum():,.0f}", border=True)

        st.subheader("How much of next week's demand can we cover?")
        c = c.sort_values("Still short")
        names = c["Product_ID"] + " " + c["Warehouse_ID"]
        fig = go.Figure()
        for part, colour in COVER.items():
            fig.add_bar(y=names, x=c[part], name=part, orientation="h", marker=dict(color=colour, line=dict(color="white", width=1)),
                        text=[f"{v:.0f}" if v >= 25 else "" for v in c[part]], textposition="inside", insidetextanchor="middle", textangle=0,
                        textfont=dict(color=INK if part == "Likely deliveries" else "white"), hovertemplate="%{x:.0f} units")
        fig.update_layout(barmode="stack", bargap=.25, hovermode="y unified", legend_traceorder="normal")
        fig.update_xaxes(visible=False)
        show(fig, 90 + 30 * len(c))
        st.caption("Each bar is one week's demand, in units. Likely deliveries are not certain: in past weeks, relying on them missed 7 of 98 stockouts.")

        st.subheader("Look at one shortage")
        worst = c.assign(all=c.groupby("Product_ID")["Still short"].transform("sum")).sort_values(["all", "Still short"], ascending=False)
        chosen = st.selectbox("Product and warehouse", [f"{p} in {w}" for p, w in worst[SERIES].itertuples(index=False)])
        pair = tuple(chosen.split(" in "))
        days, x = data.by_day(s, pair), s["pairs"].loc[pair]
        covered = days[["Stock", "Likely deliveries", "Transfers"]].sum().sum()
        if covered < 1:
            st.error(f"**{chosen} is already out of stock.** Customers are likely to want about {x['likely_demand']:.0f} units next week, "
                     f"{days['Still short'].min():.0f} to {days['Still short'].max():.0f} a day. No likely delivery or transfer can help, so the actions below are what is left.")
        else:
            st.markdown(f"Customers are likely to want about **{x['likely_demand']:.0f}** units. We could cover **{covered:.0f}** and would still be short of **{days['Still short'].sum():.0f}**.")
            fig = go.Figure()
            for part, colour in COVER.items():
                if days[part].sum() >= .5:
                    fig.add_bar(x=days["Date"], y=days[part], name=part, marker_color=colour, hovertemplate="%{y:.0f}")
            fig.update_layout(barmode="stack", bargap=.4, hovermode="x unified", legend_traceorder="normal", showlegend=True)
            fig.update_yaxes(gridcolor=GRID, title="Units a day")
            fig.update_xaxes(tickformat="%a %d %b", dtick=86400000)
            show(fig, 320)
        acts = s["actions"].set_index(SERIES)
        if pair in acts.index:
            st.markdown("##### What to do")
            for r in acts.loc[[pair]].itertuples():
                st.markdown(f"**{r.action}.** {r.detail}  \nIn time: {r.in_time}. Approval: {r.approval}. Source: {r.source}.")

    st.subheader("Transfers that help")
    t = s["transfers"]
    t = t[t["Product_ID"].isin(products) & t["to"].isin(warehouses)]
    if t.empty:
        st.write("No warehouse can spare stock for this selection.")
    else:
        table(t.rename(columns={"Product_ID": "Product", "from": "From", "to": "To", "units": "Units"}))
    st.caption("If a likely delivery already covers the shortage, the transfer is a backup in case it does not come. Transfers take 5 days [DOC-001]. The sending warehouse keeps 14 days of high demand, which is our assumption.")

    st.subheader("P101 priority order")
    size = st.number_input("How many units does the customer want? This is not in the data.", 0, 5000, 500, 50)
    o = s["p101"].copy()
    limit = pd.to_numeric(o["covers_up_to"], errors="coerce")
    o["enough"] = ["Not confirmed" if pd.isna(v) else "Yes" if v >= size else f"No, {size - v:.0f} short" for v in limit]
    o["covers_up_to"] = o["covers_up_to"].astype(str)
    st.table(o[["option", "covers_up_to", "enough", "timing", "extra_cost", "source"]].rename(columns={
        "option": "Option", "covers_up_to": "Covers up to", "enough": "Enough?", "timing": "Timing", "extra_cost": "Extra cost", "source": "Source"}).set_index("Option"))


def suppliers():
    st.header("Suppliers")
    card = s["card"].reset_index()
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Share of deliveries that came late")
        c = card.sort_values("late_share")
        fig = go.Figure(go.Bar(x=c["late_share"], y=c["Supplier_ID"], orientation="h", marker_color=SAND, width=.6, text=[f"{v:.0%}" for v in c["late_share"]], textposition="outside", hoverinfo="skip"))
        fig.update_xaxes(visible=False, range=[0, .75])
        show(fig, 300)
    with right:
        st.subheader("Scorecard")
        waiting = s["waiting"].groupby("Supplier_ID").size()
        table(pd.DataFrame({"Supplier": card["Supplier_ID"], "Average days late": card["average_days_late"], "Order delivered in full": card["fill_rate"] * 100,
                            "Not yet arrived": card["Supplier_ID"].map(waiting)}),
              **{"Average days late": st.column_config.NumberColumn(format="%.1f"), "Order delivered in full": st.column_config.NumberColumn("Units delivered", format="%.0f%%")})
    st.subheader("Orders not yet arrived")
    w = pick(s["waiting"])
    verdicts = st.pills("Will it arrive in the next 7 days?", ["Likely", "Doubtful", "Too late"], selection_mode="multi", default=["Likely", "Doubtful", "Too late"])
    w = w[w["verdict"].isin(verdicts)].sort_values("Promised_Date")
    table(w[["PO_ID", "Supplier_ID", *SERIES, "Ordered_Units", "Promised_Date", "expected_date", "verdict", "reason"]].assign(
        expected_date=[f"{d.day} {d:%b}" if v != "Doubtful" else "Not known" for d, v in zip(w["expected_date"], w["verdict"])]).rename(columns={
        "PO_ID": "Order", "Supplier_ID": "Supplier", "Product_ID": "Product", "Warehouse_ID": "Warehouse", "Ordered_Units": "Units", "Promised_Date": "Promised",
        "expected_date": "Expected", "verdict": "Verdict", "reason": "Why"}), Promised=DATE)
    st.caption("Expected dates are estimates from each supplier's past delays. Stock receipts do not match supplier orders in the data.")
    st.subheader("What suppliers have told us")
    m = documents()
    for r in m[m["Document_Type"].isin(["Supplier Notice", "Supplier Email"])].sort_values("Effective_Date", ascending=False).itertuples():
        st.markdown(f"**{r.Effective_Date:%d %b}, {r.Document_ID}.** {r.Document_Text}")


def brief():
    import planner_answer as pa
    st.header("Action plan")
    q = st.text_input("Search supplier notices and company policies", placeholder="Can WH-SOUTH receive goods on a Saturday?", icon=":material/search:")
    if q:
        from document_search import WEAK
        found = searcher().search(q)
        with st.container(border=True):
            if found["score"].iloc[0] < WEAK:
                st.warning("Weak match: the documents may not answer this question.")
            for r in found.itertuples():
                st.markdown(f"**{r.Title}** ({r.Document_ID}, {r.Effective_Date:%d %b})  \n{r.Document_Text}")

    a, b = st.columns([4, 1], vertical_alignment="center")
    a.subheader("This week's main question")
    refresh = b.button("Update answer", icon=":material/refresh:", width="stretch", help="Writes the answer again from the latest figures and documents. This can take up to a minute.")
    st.markdown(pa.QUESTION)
    if change:
        st.info("This page uses the original forecast, not the demand change set in the sidebar.")
    if refresh:
        with st.spinner("Reading the figures and documents…"):
            used, text, notes, _ = pa.answer("auto")  # tries each AI in turn
        if used == "template":  # none worked, so keep the last good answer
            st.warning("Could not write a new answer right now.")
            with st.expander("Why?"):
                st.text("\n".join(notes))
        else:
            pa.save(used, text)
    saved = pa.last_ai_answer()
    if saved:
        used, text = saved
        with st.container(border=True):
            st.markdown(text.replace("## ", "#### "))
        st.caption(f"Written by AI ({used.capitalize()}) from our figures and documents. An answer is rejected if it contains a number or document we did not supply. Please still read it with care.")
    else:
        st.info("There is no saved answer for the current figures. Select “Update answer” to write one.")


PAGES = [(brief, "Action plan", "description"), (command_center, "Overview", "dashboard"),
         (demand_forecast, "Demand forecast", "trending_up"),
         (shortages, "Shortages", "inventory_2"), (suppliers, "Suppliers", "local_shipping")]
st.navigation({"Stock Radar": [
    st.Page(f, title=title, icon=f":material/{icon}:", url_path=title.lower().replace(" ", "-"), default=n == 0)
    for n, (f, title, icon) in enumerate(PAGES)]}).run()
