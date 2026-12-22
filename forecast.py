"""Forecasting methods. Each takes the demand table up to today and predicts the next 7 days.

The table has one row per day and one column per product/warehouse pair.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

CLEAN = Path(__file__).parent / "data" / "clean"
SERIES = ["Product_ID", "Warehouse_ID"]
DAYS = 7


def load_demand():
    df = pd.read_csv(CLEAN / "demand.csv", parse_dates=["Date"])
    table = df.pivot(index="Date", columns=SERIES, values="demand").asfreq("D")
    recorded = df.pivot(index="Date", columns=SERIES, values="demand_source") != "estimated"
    return table, recorded


def next_days(history):
    return pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=DAYS)


def as_table(values, history):
    return pd.DataFrame(values, index=next_days(history), columns=history.columns).clip(lower=0)


# ---------- Simple methods ----------
def same_day_last_week(history):
    return as_table(history.iloc[-7:].to_numpy(), history)


def average_7_days(history):
    return as_table(np.tile(history.iloc[-7:].mean().to_numpy(), (DAYS, 1)), history)


def average_x_weekday(history):
    """7-day average, raised on busy weekdays and lowered on quiet ones."""
    relative = (history / history.mean()).mean(axis=1)
    factor = relative.groupby(relative.index.day_of_week).mean()
    factor = factor / factor.mean()
    return average_7_days(history).mul(factor.loc[next_days(history).day_of_week].to_numpy(), axis=0)


# ---------- Statistical methods: one model per series ----------
def per_series(history, fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return as_table(np.column_stack([fit(history[c].to_numpy()) for c in history]), history)


def ets(history):
    return per_series(history, lambda y: ExponentialSmoothing(
        y, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit().forecast(DAYS))


def sarima(history):
    return per_series(history, lambda y: SARIMAX(
        y, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False, maxiter=50).forecast(DAYS))


# ---------- Machine learning: one model for all series ----------
def features(values, dates, today, ahead):
    """What we know on day `today` about day `today + ahead`, relative to the 14-day average."""
    level = values[today - 13:today + 1].mean(axis=0)
    weekday = (dates[0] + pd.Timedelta(days=today + ahead)).day_of_week
    n = values.shape[1]
    columns = [values[today - 2:today + 1].mean(axis=0) / level,
               values[today - 6:today + 1].mean(axis=0) / level,
               values[today + ahead - 7] / level,
               values[today + ahead - 14] / level,
               np.full(n, ahead)]
    columns += [np.full(n, float(weekday == d)) for d in range(7)]
    return np.column_stack(columns), level


def machine_learning(history, model):
    values, dates, last = history.to_numpy(), history.index, len(history) - 1
    X, y = [], []
    for today in range(13, last):
        for ahead in range(1, min(DAYS, last - today) + 1):  # targets never go past today
            x, level = features(values, dates, today, ahead)
            X.append(x)
            y.append(values[today + ahead] / level)
    model.fit(np.vstack(X), np.concatenate(y))
    rows = []
    for ahead in range(1, DAYS + 1):
        x, level = features(values, dates, last, ahead)
        rows.append(model.predict(x) * level)
    return as_table(np.vstack(rows), history)


def ridge(history):
    return machine_learning(history, Ridge(alpha=1.0))


def random_forest(history):
    return machine_learning(history, RandomForestRegressor(
        n_estimators=200, min_samples_leaf=20, max_features=0.5, random_state=0))


def gradient_boosting(history):
    return machine_learning(history, HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0))


# Ordered from simplest to most complex.
METHODS = {
    "Same day last week": same_day_last_week,
    "7-day average": average_7_days,
    "7-day average x weekday": average_x_weekday,
    "Exponential smoothing (ETS)": ets,
    "SARIMA": sarima,
    "Ridge regression": ridge,
    "Random forest": random_forest,
    "Gradient boosting": gradient_boosting,
}

# Practically tied with the 7-day average x weekday in the backtest; chosen as a simple, explainable ML model.
CHOSEN = "Ridge regression"
