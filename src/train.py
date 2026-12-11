"""Train the supplier late-delivery model. Run: python src/train.py
USE: for a new purchase order, the probability that it arrives after the promised date."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from common import DATA, MODELS, REPORTS
from features import CAT, NUM, WINDOW, add_features, add_qty_ratio, recent_performance, usual_qty

po = pd.read_csv(DATA / "purchase_orders.csv", parse_dates=["order_date", "arrival_date"])
df = add_features(po)

# Time-ordered split: oldest 64% train, next 16% validation (to choose the model), latest 20% test (reported once).
c_val, c_test = df.order_date.quantile(0.64), df.order_date.quantile(0.8)
va = df[(df.order_date >= c_val) & (df.order_date < c_test)]; te = df[df.order_date >= c_test]

def prepare(train, *others):
    """Fill gaps and compute the order-size ratio using TRAIN rows only; returns the prepared frames and the references."""
    fill = {"recent_late_rate": float(train.late.mean()), "recent_avg_delay": float((train.actual_days - train.promised_days).clip(lower=0).mean())}
    usual = usual_qty(train)
    return [add_qty_ratio(d, usual).fillna(fill) for d in (train, *others)], fill, usual

pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])
models = {"Logistic Regression": LogisticRegression(max_iter=2000),
          "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)}

# Purge: a training order whose delivery arrives AFTER the cut date would reveal the future, so it is left out.
tr = df[(df.order_date < c_val) & (df.arrival_date < c_val)]
(tr_p, va_p), _, _ = prepare(tr, va)
val_auc = {}
for name, m in models.items():
    p = Pipeline([("pre", clone(pre)), ("m", clone(m))]).fit(tr_p[CAT + NUM], tr_p.late)
    val_auc[name] = roc_auc_score(va_p.late, p.predict_proba(va_p[CAT + NUM])[:, 1])
best_name = max(val_auc, key=val_auc.get)              # chosen on validation, never on the test set

full = df[(df.order_date < c_test) & (df.arrival_date < c_test)]
(full_p, te_p), fill, usual = prepare(full, te)
res, best, best_p = {}, None, None
for name, m in models.items():
    p = Pipeline([("pre", clone(pre)), ("m", clone(m))]).fit(full_p[CAT + NUM], full_p.late)
    pr = p.predict_proba(te_p[CAT + NUM])[:, 1]
    res[name] = {"ROC_AUC": round(roc_auc_score(te_p.late, pr), 3), "PR_AUC": round(average_precision_score(te_p.late, pr), 3),
                 "Brier": round(brier_score_loss(te_p.late, pr), 3)}
    if name == best_name: best, best_p = p, pr
# simple baseline a buyer could use: "this supplier's overall late rate in the training period"
sup_rate = full.groupby("supplier").late.mean(); base_p = te.supplier.map(sup_rate).values
res["Baseline (supplier average)"] = {"ROC_AUC": round(roc_auc_score(te.late, base_p), 3), "PR_AUC": round(average_precision_score(te.late, base_p), 3),
                                      "Brier": round(brier_score_loss(te.late, base_p), 3)}
res["test_late_rate"] = round(float(te.late.mean()), 3); res["chosen_model"] = best_name
print(json.dumps(res, indent=1))

# calibration: when the model says 30%, do about 30% arrive late?
cal = pd.DataFrame({"p": best_p, "late": te_p.late.values}); cal["bin"] = pd.qcut(cal.p, 8, duplicates="drop")
calib = cal.groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("late", "mean"), orders=("late", "size")).round(3)
res["calibration"] = {"max_gap": round(float((calib.predicted - calib.actual).abs().max()), 3)}
print(calib.to_string())

# supplier scorecard and typical delay when late (used by the stock-out risk simulation)
sc = df.groupby("supplier").agg(orders=("po_id", "count"), late_rate=("late", "mean"), promised_days=("promised_days", "mean"))
late_only = df[df.late == 1]
sc["avg_delay_when_late"] = (late_only.actual_days - late_only.promised_days).groupby(late_only.supplier).mean()
sc["last_90d_late_rate"] = df[df.order_date >= df.order_date.max() - pd.Timedelta(days=90)].groupby("supplier").late.mean()
sc.round(3).to_csv(REPORTS / "supplier_scorecard.csv")
# each supplier's recent performance as of TODAY (the day after the last data), used when scoring new orders
today = po.arrival_date.max().normalize() + pd.Timedelta(days=1)
latest = {s: recent_performance(po, s, today) for s in po.supplier.unique()}
joblib.dump({"model": best, "name": best_name, "metrics": res, "features": CAT + NUM, "latest": latest, "fill": fill, "usual": usual},
            MODELS / "late_model.joblib")
with open(REPORTS / "metrics.json", "w") as f: json.dump(res, f, indent=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot([0, .8], [0, .8], "--", c="grey"); ax[0].plot(calib.predicted, calib.actual, "o-"); ax[0].set_xlabel("predicted late probability"); ax[0].set_ylabel("share actually late"); ax[0].set_title("Calibration (test orders)")
sc.late_rate.sort_values().plot.barh(ax=ax[1], title="Late delivery rate by supplier"); plt.tight_layout(); plt.savefig(REPORTS / "model_check.png", dpi=110)
