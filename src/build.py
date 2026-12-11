"""Seller (supplier) risk on real Olist data: which orders will the seller hand to the carrier late?"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

R = "data/raw/"
D = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"]
o = pd.read_csv(R + "olist_orders_dataset.csv", parse_dates=D)
it = pd.read_csv(R + "olist_order_items_dataset.csv", parse_dates=["shipping_limit_date"])
pr = pd.read_csv(R + "olist_products_dataset.csv")
se = pd.read_csv(R + "olist_sellers_dataset.csv")
tr = pd.read_csv(R + "product_category_name_translation.csv")
pr["cat"] = pr.product_category_name.map(dict(zip(tr.product_category_name, tr.product_category_name_english))).fillna("other")
# one row per order and seller: the seller promises to hand over by shipping_limit_date
g = it.merge(pr[["product_id", "cat", "product_weight_g"]], on="product_id").groupby(["order_id", "seller_id"]).agg(
    limit=("shipping_limit_date", "max"), price=("price", "sum"), n_items=("order_item_id", "count"), weight=("product_weight_g", "sum"), cat=("cat", "first")).reset_index()
g = g.merge(o[["order_id", "order_status", *D]], on="order_id").merge(se[["seller_id", "seller_state"]], on="seller_id")
g = g[g.order_status.isin(["delivered", "shipped", "invoiced", "processing"]) | g.order_delivered_carrier_date.notna()]
g = g.dropna(subset=["order_delivered_carrier_date", "order_approved_at"]).copy()
g["late_handoff"] = (g.order_delivered_carrier_date.dt.normalize() > g.limit.dt.normalize()).astype(int)
g["allowance_days"] = (g.limit - g.order_approved_at).dt.total_seconds() / 86400   # time the seller is given
g["approval_hours"] = (g.order_approved_at - g.order_purchase_timestamp).dt.total_seconds() / 3600
g["dow"], g["hour"] = g.order_purchase_timestamp.dt.dayofweek, g.order_purchase_timestamp.dt.hour
g = g.sort_values("order_purchase_timestamp").reset_index(drop=True)
print("seller-orders:", len(g), "sellers:", g.seller_id.nunique(), f"late hand-off rate: {g.late_handoff.mean():.1%}")

# leak-free seller history: only orders whose hand-off already happened before this order was placed
past = g[["seller_id", "order_delivered_carrier_date", "late_handoff"]].sort_values("order_delivered_carrier_date")
hist_late, hist_n = np.full(len(g), np.nan), np.zeros(len(g))
by = {k: v for k, v in past.groupby("seller_id")}
for i, (sid, t) in enumerate(zip(g.seller_id.values, g.order_purchase_timestamp.values)):
    h = by[sid]; h = h[(h.order_delivered_carrier_date < t) & (h.order_delivered_carrier_date >= t - np.timedelta64(120, "D"))]
    hist_n[i] = len(h)
    if len(h) >= 5: hist_late[i] = h.late_handoff.mean()
g["seller_late_rate_120d"], g["seller_orders_120d"] = hist_late, hist_n

NUM = ["allowance_days", "approval_hours", "price", "weight", "n_items", "dow", "hour", "seller_late_rate_120d", "seller_orders_120d"]
CAT = ["cat", "seller_state"]
cut_tr, cut_te = pd.Timestamp("2018-03-01"), pd.Timestamp("2018-05-01")
train = g[(g.order_purchase_timestamp < cut_tr) & (g.order_delivered_carrier_date < cut_tr)]  # only outcomes known at the cut-off
test = g[g.order_purchase_timestamp >= cut_te]
print(f"train {len(train)} ({train.late_handoff.mean():.1%} late), test {len(test)} ({test.late_handoff.mean():.1%} late)")
lin = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM), ("c", OneHotEncoder(handle_unknown="ignore", max_categories=30), CAT)])
gb = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)], remainder="passthrough")
cols = CAT + NUM
models = {"Logistic regression": Pipeline([("p", lin), ("m", LogisticRegression(max_iter=1000))]),
          "Gradient boosting": Pipeline([("p", gb), ("m", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=40, categorical_features=[0, 1], random_state=42))])}
res = {"Base rate": {"ROC_AUC": 0.5, "PR_AUC": round(float(test.late_handoff.mean()), 3), "top10_capture": 0.10}}
for k, m in models.items():
    m.fit(train[cols], train.late_handoff)
    s = m.predict_proba(test[cols])[:, 1]
    top = np.argsort(-s, kind="stable")[: int(len(s) * 0.1)]
    res[k] = {"ROC_AUC": round(roc_auc_score(test.late_handoff, s), 3), "PR_AUC": round(average_precision_score(test.late_handoff, s), 3),
              "top10_capture": round(float(test.late_handoff.values[top].sum() / test.late_handoff.sum()), 3)}
print(json.dumps(res))
best = max(models, key=lambda k: res[k]["ROC_AUC"])
fit_set = g[g.order_delivered_carrier_date < cut_te]
joblib.dump(models[best].fit(fit_set[cols], fit_set.late_handoff), "models/seller_model.joblib")

# seller scorecard: sellers with at least 30 orders
sc = g.groupby("seller_id").agg(orders=("order_id", "count"), late_handoff_rate=("late_handoff", "mean"), avg_allowance_days=("allowance_days", "mean"),
                                state=("seller_state", "first"), main_category=("cat", lambda s: s.mode().iat[0])).reset_index()
sc = sc[sc.orders >= 30].sort_values("late_handoff_rate", ascending=False)
sc["late_handoff_rate"] = (100 * sc.late_handoff_rate).round(1); sc["avg_allowance_days"] = sc.avg_allowance_days.round(1)
sc["seller_id"] = sc.seller_id.str[:8]  # shortened anonymised id
sc.to_csv("reports/seller_scorecard.csv", index=False)
ps = g.groupby(g.order_purchase_timestamp.dt.to_period("M")).late_handoff.mean().mul(100)
ps = ps[(ps.index >= "2017-01") & (ps.index <= "2018-08")]
ax = ps.plot(color="#c0392b", marker="o", figsize=(7, 3.2)); ax.set_ylabel("Late hand-offs (%)"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig("reports/late_handoff_by_month.png", dpi=120); plt.close()
j = g[g.order_delivered_customer_date.notna()].copy(); j["late_total"] = (j.order_delivered_customer_date - j.order_delivered_carrier_date).dt.days
json.dump({"results": res, "best": best, "n": int(len(g)), "sellers": int(g.seller_id.nunique()), "rate": round(float(g.late_handoff.mean()), 3), "test_n": int(len(test)),
           "cats": sorted(g.cat.unique()), "states": sorted(g.seller_state.unique()), "allow_median": round(float(g.allowance_days.median()), 1),
           "rate_by_allowance": {str(k): round(float(v), 3) for k, v in g.groupby(pd.cut(g.allowance_days, [-1, 1, 2, 3, 5, 100], labels=["<1 day", "1-2 days", "2-3 days", "3-5 days", "5+ days"]), observed=True).late_handoff.mean().items()}},
          open("models/metrics.json", "w"), indent=1)
