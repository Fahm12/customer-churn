"""Monthly customer snapshots: features from history, label from the 90 days after.

A customer is churned at snapshot S when they place no order in [S, S+90 days).
Every feature is built from rows before S only, so nothing about the outcome can
reach the model. tests/test_snapshots.py checks that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_DAYS = 90
ACTIVE_DAYS = 180
MIN_ORDERS = 2


def snapshot_dates(start: str = "2010-02-01", end: str = "2011-09-01") -> list[pd.Timestamp]:
    return list(pd.date_range(start=start, end=end, freq="MS"))


def build_snapshot(orders: pd.DataFrame, at: pd.Timestamp, horizon: int = HORIZON_DAYS,
                   active_days: int = ACTIVE_DAYS) -> pd.DataFrame:
    hist = orders[orders["ts"] < at]
    if hist.empty:
        return pd.DataFrame()
    future = orders[(orders["ts"] >= at) & (orders["ts"] < at + pd.Timedelta(days=horizon))]
    hist = hist.copy()
    hist["line_total"] = hist["quantity"] * hist["price"]

    last = hist.groupby("customer_id")["ts"].max()
    first = hist.groupby("customer_id")["ts"].min()
    invoices = hist.groupby(["customer_id", "invoice"])["ts"].min().reset_index()
    per_customer = invoices.groupby("customer_id")["ts"].agg(
        orders_total="size", last_invoice="max", first_invoice="min")
    money = hist.groupby("customer_id").agg(
        lines_total=("invoice", "size"), spend_total=("line_total", "sum"),
        items=("stock_code", "nunique"), country=("country", "first"))

    g = pd.DataFrame({
        "recency_days": (at - last).dt.days,
        "tenure_days": (last - first).dt.days,
    })
    g = g.join(per_customer[["orders_total"]]).join(money)

    def count_since(days: int) -> pd.Series:
        cut = at - pd.Timedelta(days=days)
        inv = invoices[invoices["ts"] >= cut]
        return inv.groupby("customer_id").size().reindex(g.index).fillna(0)

    g["orders_30d"] = count_since(30)
    g["orders_90d"] = count_since(90)
    g["orders_prior90d"] = g["orders_90d"] - g["orders_30d"]
    g["avg_order_value"] = g["spend_total"] / g["orders_total"].clip(lower=1)
    g["items_per_order"] = g["items"] / g["orders_total"].clip(lower=1)
    span = (per_customer["last_invoice"] - per_customer["first_invoice"]).dt.days.reindex(g.index)
    g["mean_gap_days"] = (span / (g["orders_total"] - 1).clip(lower=1)).fillna(0)

    # Repeat customers only. A customer with one order who never comes back is not
    # a churn problem, they were a one-off buyer, and including them pushed the
    # base rate to 61% and made the whole question trivial. The filter is in the
    # README with that reason.
    g = g[(g["recency_days"] <= active_days) & (g["orders_total"] >= MIN_ORDERS)]
    g["label"] = (~g.index.isin(future["customer_id"].unique())).astype(int)
    g["snapshot"] = at
    return g.reset_index()


def build_all(orders: pd.DataFrame) -> pd.DataFrame:
    frames = [build_snapshot(orders, at) for at in snapshot_dates()]
    return pd.concat([f for f in frames if not f.empty], ignore_index=True)


FEATURES = ["recency_days", "tenure_days", "orders_total", "lines_total", "spend_total",
            "items", "avg_order_value", "items_per_order", "orders_30d", "orders_90d",
            "orders_prior90d", "mean_gap_days"]
