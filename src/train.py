"""Train on early snapshots, test on later ones, and report per-snapshot numbers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.snapshots import FEATURES

SPLIT = pd.Timestamp("2011-01-01")
TOP_FRACTION = 0.10


def precision_at(scores: np.ndarray, y: np.ndarray, fraction: float) -> float:
    k = max(1, int(len(scores) * fraction))
    idx = np.argsort(-scores)[:k]
    return float(y[idx].mean())


def evaluate(d: pd.DataFrame) -> dict:
    train = d[d["snapshot"] < SPLIT]
    test = d[d["snapshot"] >= SPLIT]
    X_tr, y_tr = train[FEATURES], train["label"].astype(int)

    logit = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    logit.fit(X_tr, y_tr)
    boost = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0)
    boost.fit(X_tr, y_tr)

    rows = []
    for snap, part in test.groupby("snapshot"):
        y = part["label"].to_numpy()
        p_logit = logit.predict_proba(part[FEATURES])[:, 1]
        p_boost = boost.predict_proba(part[FEATURES])[:, 1]
        # baseline: the naive rule, sort by recency (longest silent first)
        p_rule = part["recency_days"].to_numpy(dtype=float)
        # how much of the money that walks away sits inside the top 10% of the list
        k = max(1, int(len(part) * TOP_FRACTION))
        top_idx = np.argsort(-p_logit)[:k]
        churned = y == 1
        spend = part["spend_total"].to_numpy(dtype=float)
        churned_spend = spend[churned].sum()
        # share of the money that actually walks away that the list catches,
        # counting only customers who really churned inside the list
        value_share = float(spend[top_idx][churned[top_idx]].sum() / churned_spend) if churned_spend > 0 else 0.0
        # second list: rank by expected loss (risk times what they spend), which is
        # the list to work if the question is money rather than headcount
        expected = p_logit * spend
        top_loss = np.argsort(-expected)[:k]
        loss_share = float(spend[top_loss][churned[top_loss]].sum() / churned_spend) if churned_spend > 0 else 0.0
        loss_precision = float(y[top_loss].mean())
        rows.append({
            "value_share_in_top_10pct": round(value_share, 4),
            "loss_share_in_top_10pct": round(loss_share, 4),
            "loss_precision_at_10pct": round(loss_precision, 4),
            "snapshot": str(snap.date()),
            "customers": int(len(part)),
            "churn_rate": round(float(y.mean()), 4),
            "rule_recency": {"auc": round(float(roc_auc_score(y, p_rule)), 4),
                             "precision_at_10pct": round(precision_at(p_rule, y, TOP_FRACTION), 4)},
            "logistic": {"auc": round(float(roc_auc_score(y, p_logit)), 4),
                         "precision_at_10pct": round(precision_at(p_logit, y, TOP_FRACTION), 4)},
            "boosting": {"auc": round(float(roc_auc_score(y, p_boost)), 4),
                         "precision_at_10pct": round(precision_at(p_boost, y, TOP_FRACTION), 4)},
        })

    def mean_of(key: str, metric: str) -> float:
        return round(float(np.mean([r[key][metric] for r in rows])), 4)

    summary = {
        "split": str(SPLIT.date()),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_snapshots": len(rows),
        "mean_churn_rate": round(float(test["label"].mean()), 4),
        "top_fraction": TOP_FRACTION,
        "rule_recency": {"auc": mean_of("rule_recency", "auc"),
                         "precision_at_10pct": mean_of("rule_recency", "precision_at_10pct")},
        "logistic": {"auc": mean_of("logistic", "auc"),
                     "precision_at_10pct": mean_of("logistic", "precision_at_10pct")},
        "boosting": {"auc": mean_of("boosting", "auc"),
                     "precision_at_10pct": mean_of("boosting", "precision_at_10pct")},
        "mean_value_share_in_top_10pct": round(float(np.mean([r["value_share_in_top_10pct"] for r in rows])), 4),
        "mean_loss_share_in_top_10pct": round(float(np.mean([r["loss_share_in_top_10pct"] for r in rows])), 4),
        "mean_loss_precision_at_10pct": round(float(np.mean([r["loss_precision_at_10pct"] for r in rows])), 4),
        "per_snapshot": rows,
    }
    Path("docs").mkdir(exist_ok=True)
    Path("docs/results.json").write_text(json.dumps(summary, indent=2))
    export(logit, Path("docs/model.json"))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_snapshot"}, indent=2))
    for r in rows:
        print(r["snapshot"], r["customers"], "churn", r["churn_rate"],
              "| rule", r["rule_recency"]["precision_at_10pct"],
              "| logit", r["logistic"]["precision_at_10pct"],
              "| boost", r["boosting"]["precision_at_10pct"])
    return summary


def export(model: Pipeline, path: Path) -> None:
    sc = model.named_steps["sc"]
    clf = model.named_steps["clf"]
    path.write_text(json.dumps({
        "features": FEATURES,
        "mean": [round(float(v), 6) for v in sc.mean_],
        "scale": [round(float(v), 6) for v in sc.scale_],
        "coef": [round(float(v), 6) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
        "note": "logistic regression trained on snapshots before 2011-01-01",
    }, indent=2))


if __name__ == "__main__":
    evaluate(pd.read_pickle("data/snapshots.pkl"))
