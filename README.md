# Which customers stop buying?

**Built by Fahmy Waleed** · [LinkedIn](https://www.linkedin.com/in/fahmy-waleed/) · [GitHub](https://github.com/Fahm12)

A wholesaler's customer list is not one list. At any month end, some customers will order again next week, some are drifting, and some have already gone quiet without anyone noticing. The useful question is not "how much will we sell", it is "who on this list is about to stop, and who do I call first".

This trains that ranking on real invoices and measures it against the thing a person would do by hand: sort the list by days since the last order.

Demo: https://fahm12.github.io/customer-churn/

## The number

Two years of a UK online wholesaler's real invoices, 805,549 order lines, 5,878 customers, December 2009 to December 2011. The unit is the customer, not the line: one row per customer per month, features measured before the snapshot, label measured after it.

A customer is **churned** when they place no order in the 90 days after the snapshot. **Repeat customers only** (at least 2 orders, and an order inside the last 180 days): 39,510 customer-months over 20 monthly snapshots, 42% of them churned.

Trained on the 11 snapshots before 2011-01-01, tested on the 9 after it, month by month.

| model | AUC | precision in the top 10% of the list |
| --- | --- | --- |
| sort by days since last order (the rule) | 0.6621 | 68.3% |
| logistic regression, 12 features | **0.7539** | **77.9%** |
| gradient boosting, same features | 0.7163 | 71.9% |

46.7% of the customers in those test months churned. The top 10% of the list holds 77.9% churners, against 68.3% for sorting by recency, and the model's AUC is 0.09 higher.

Boosting is worse than logistic here and it stays in the table. With 12 features, several of them counts that grow with the customer, the trees split on those counts and lose the smooth ordering that logistic keeps.

## Two lists, two decisions

Ranking by risk is the list for a retention call. Ranking by **risk times what the customer spends** is the list for a budget, and the two do not agree:

| top 10% of the list | share of the money that actually walks away |
| --- | --- |
| ranked by risk | 5.9% |
| ranked by risk times spend | 30.4% |

The riskiest customers are the small ones: a customer who bought twice and went quiet is more likely to churn than a customer who spends every month, and worth much less. The money list catches five times more of the spend, at 41.1% precision, which is below the 46.7% base rate: it deliberately includes some customers who will stay because they are worth the call. That is the trade the table makes visible.

## What the model sees

Only history before the snapshot date:

- recency: days since the last order
- tenure: days between the first and the last order
- volume: orders, order lines, different items
- money: total spend, average order value, items per order
- rhythm: orders in the last 30 and 90 days, orders in the 90 days before that, average days between orders

Nothing after the snapshot. `tests/test_snapshots.py` checks that a customer whose first order comes after the snapshot is absent, and that a customer with one order is filtered out.

## What it is not

The label is "no order in the next 90 days", so a customer on holiday, or one who buys once a year, counts as churned. The data is one wholesaler, mostly UK, 2010 to 2011, and the split is a single point in time: 9 monthly test snapshots, not 9 independent datasets. This ranks customers for a call. It is not a reason to drop anyone.

The source file is the same UCI dataset I used for two other projects (demand forecasting and cancellation risk). The question and the unit of analysis are different: this one is the customer across months, not the line or the day. Saying that out loud is cheaper than having someone notice it.

## Run it

```bash
python -m src.fetch      # downloads the 45 MB workbook into data/raw/
python -m src.train      # prints the numbers above, writes docs/model.json and docs/results.json
python -m pytest -q      # 6 tests
```

Data: [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, used under its own terms.
