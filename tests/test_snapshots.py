import numpy as np
import pandas as pd

from src.snapshots import build_snapshot, FEATURES, HORIZON_DAYS, MIN_ORDERS
from src.train import precision_at


def toy():
    rows = [
        # customer 1: two orders before the snapshot, one after -> stays
        ("1001", "2010-01-05", 1, "A", 2, 10.0, "United Kingdom"),
        ("1002", "2010-01-20", 1, "A", 3, 10.0, "United Kingdom"),
        ("1003", "2010-03-10", 1, "A", 1, 10.0, "United Kingdom"),
        # customer 2: two orders before, nothing after -> churns
        ("1004", "2010-01-08", 2, "B", 5, 4.0, "France"),
        ("1005", "2010-02-10", 2, "B", 5, 4.0, "France"),
        # customer 3: one order only -> excluded by the repeat filter
        ("1006", "2010-02-20", 3, "C", 1, 9.0, "France"),
        # customer 4: first order after the snapshot -> not a customer yet
        ("1007", "2010-04-01", 4, "D", 1, 9.0, "France"),
    ]
    df = pd.DataFrame(rows, columns=["invoice", "ts", "customer_id", "stock_code", "quantity", "price", "country"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def test_label_is_no_order_inside_the_horizon():
    snap = build_snapshot(toy(), pd.Timestamp("2010-03-01"))
    labels = dict(zip(snap["customer_id"], snap["label"]))
    assert labels[1] == 0
    assert labels[2] == 1
    assert HORIZON_DAYS == 90


def test_single_order_customers_are_filtered_out():
    snap = build_snapshot(toy(), pd.Timestamp("2010-03-01"))
    assert 3 not in set(snap["customer_id"])
    assert MIN_ORDERS == 2


def test_customers_whose_first_order_is_after_the_snapshot_are_absent():
    snap = build_snapshot(toy(), pd.Timestamp("2010-03-01"))
    assert 4 not in set(snap["customer_id"])


def test_features_are_finite_and_complete():
    snap = build_snapshot(toy(), pd.Timestamp("2010-03-01"))
    assert set(FEATURES).issubset(snap.columns)
    assert np.isfinite(snap[FEATURES].to_numpy(dtype=float)).all()


def test_recency_is_measured_from_the_snapshot():
    snap = build_snapshot(toy(), pd.Timestamp("2010-03-01"))
    rec = dict(zip(snap["customer_id"], snap["recency_days"]))
    assert rec[1] == (pd.Timestamp("2010-03-01") - pd.Timestamp("2010-01-20")).days
    assert rec[2] == (pd.Timestamp("2010-03-01") - pd.Timestamp("2010-02-10")).days


def test_precision_at_takes_the_top_fraction():
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    y = np.array([1, 0, 0, 0])
    assert precision_at(scores, y, 0.25) == 1.0
    assert precision_at(scores, y, 1.0) == 0.25
