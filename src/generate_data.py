"""Simulated purchase orders (POs) and a current stock snapshot. SIMULATED: no real company data.
Run: python src/generate_data.py"""
import numpy as np
import pandas as pd
from common import CATEGORIES, DATA, SKU_CATEGORY, SUPPLIERS, WAREHOUSES

END = pd.Timestamp("2026-12-10")
CUTOFF = 25        # days: late orders take longest to arrive, so the newest orders would be missing the late ones (censoring bias)

def sigmoid(x): return 1 / (1 + np.exp(-x))

def generate(n_po=18000, days=730, seed=11):
    rng = np.random.default_rng(seed)
    start = END - pd.Timedelta(days=days - 1)
    skus = list(SKU_CATEGORY); wh = list(WAREHOUSES); sup = list(SUPPLIERS)
    demand = {(w, s): CATEGORIES[SKU_CATEGORY[s]][1] * WAREHOUSES[w][0] * rng.uniform(0.6, 1.5) for w in wh for s in skus}
    # a supplier's reliability drifts over time (slow wave + random walk) -> recent performance predicts the next delivery
    drift = {}
    for s in sup:
        walk = np.cumsum(rng.normal(0, 0.05, days)); walk -= np.linspace(0, walk[-1], days)
        drift[s] = 0.7 * np.sin(2 * np.pi * np.arange(days) / rng.uniform(150, 300) + rng.uniform(0, 6)) + walk
    rows = []
    for _ in range(n_po):
        d = int(rng.integers(0, days - CUTOFF)); date = start + pd.Timedelta(days=d)   # orders stop 25 days before today, so every order has arrived by today
        w, s, k = rng.choice(wh), rng.choice(sup, p=[.16, .16, .15, .12, .12, .1, .1, .09]), rng.choice(skus)
        qty = int(demand[(w, k)] * rng.integers(10, 41))
        promised = int(max(2, SUPPLIERS[s][1] + rng.integers(-1, 2)))
        monsoon, festival = int(date.month in (6, 7, 8, 9)), int(date.month in (10, 11))
        logit = (-1.7 + SUPPLIERS[s][0] + drift[s][d] + 0.6 * monsoon + 0.5 * festival + WAREHOUSES[w][1]
                 + 0.35 * (qty > demand[(w, k)] * 30) - 0.1 * (promised - 7))
        late = rng.random() < sigmoid(logit)
        actual = promised + 1 + int(rng.gamma(2, 1.3)) if late else max(1, promised - int(rng.random() < 0.2))
        rows.append((date, w, s, k, SKU_CATEGORY[k], qty, promised, monsoon, festival, actual))
    po = pd.DataFrame(rows, columns=["order_date", "warehouse", "supplier", "sku", "category", "qty", "promised_days",
                                     "monsoon", "festival", "actual_days"])
    po["arrival_date"] = po.order_date + pd.to_timedelta(po.actual_days, unit="D")
    po["late"] = (po.actual_days > po.promised_days).astype(int)
    po = po[po.arrival_date <= END].sort_values("order_date").reset_index(drop=True)   # only POs already received
    po.insert(0, "po_id", [f"PO{i:06d}" for i in range(len(po))])
    # current stock snapshot: what is on the shelf today and which purchase order is on the way
    snap = []
    for w in wh:
        for k in skus:
            dm = demand[(w, k)]; has_po = rng.random() < 0.6
            row = dict(warehouse=w, sku=k, category=SKU_CATEGORY[k], on_hand=int(dm * rng.uniform(0.8, 16)),
                       daily_demand=round(dm, 1), demand_cv=round(rng.uniform(0.2, 0.5), 2), open_po=int(has_po),
                       po_supplier=None, po_qty=0, po_promised_days=0, po_days_left=0)
            if has_po:
                s = rng.choice(sup); pr = int(max(2, SUPPLIERS[s][1] + rng.integers(-1, 2)))
                row.update(po_supplier=s, po_qty=int(dm * rng.integers(10, 41)), po_promised_days=pr, po_days_left=int(rng.integers(1, pr + 1)))
            snap.append(row)
    return po, pd.DataFrame(snap)

if __name__ == "__main__":
    po, snap = generate()
    po.to_csv(DATA / "purchase_orders.csv", index=False); snap.to_csv(DATA / "stock_snapshot.csv", index=False)
    print(po.shape, "late rate:", round(po.late.mean(), 3)); print(po.groupby("supplier").late.mean().round(2).to_dict())
    print(snap.shape, "with open PO:", int(snap.open_po.sum()))
