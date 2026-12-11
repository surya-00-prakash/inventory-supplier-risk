"""Stock-out risk: will the shelf run empty before the purchase order arrives?
Uses the late-delivery model plus a Monte Carlo simulation of demand and delay."""
import numpy as np
import pandas as pd
import zlib
from features import CAT, NUM, add_qty_ratio

END = pd.Timestamp("2026-12-10")        # last day of the data; "today" is the day after
DELAY_SHAPE, DELAY_SCALE = 2.0, 1.3        # delay days when late = 1 + Gamma(2, 1.3), same as the data simulation
N_SIM = 3000

def late_probability(M, supplier, category, warehouse, qty, promised, month):
    """Probability that a purchase order arrives late (uses the supplier's recent performance)."""
    rate, delay = M["latest"].get(supplier, (M["fill"]["recent_late_rate"], M["fill"]["recent_avg_delay"]))
    row = pd.DataFrame([{"supplier": supplier, "category": category, "warehouse": warehouse, "qty": qty, "promised_days": promised,
                         "monsoon": int(month in (6, 7, 8, 9)), "festival": int(month in (10, 11)), "month": month,
                         "recent_late_rate": rate, "recent_avg_delay": delay}])
    row = add_qty_ratio(row, M["usual"])                 # same function as in training
    return float(M["model"].predict_proba(row[CAT + NUM])[0, 1])

def stockout_table(M, snap, seed=0, safety_days=3):
    """One row per warehouse-product with stock-out probability and a suggested order quantity."""
    month = (END + pd.Timedelta(days=1)).month; out = []
    for r in snap.itertuples():
        # one random stream per product, so its risk is the same whether the table shows all warehouses or just one
        rng = np.random.default_rng(zlib.crc32(f"{r.warehouse}|{r.sku}".encode()) + seed)
        if r.open_po:
            p_late = late_probability(M, r.po_supplier, r.category, r.warehouse, r.po_qty, r.po_promised_days, month)
            wait = r.po_days_left + np.where(rng.random(N_SIM) < p_late, 1 + rng.gamma(DELAY_SHAPE, DELAY_SCALE, N_SIM), 0)
        else:
            p_late, wait = np.nan, np.full(N_SIM, 7.0)          # no order placed: an order placed today takes about 7 days
        wait = np.ceil(wait)
        mult = rng.gamma(1 / r.demand_cv ** 2, r.demand_cv ** 2, N_SIM)  # demand level varies around the average
        demand = rng.poisson(r.daily_demand * wait * mult)
        risk = float((demand >= r.on_hand).mean())
        short = float(np.maximum(demand - r.on_hand, 0).mean())
        exp_wait = float(wait.mean())
        suggest = 0 if r.open_po else int(max(0, np.ceil(r.daily_demand * (exp_wait + safety_days) - r.on_hand)))
        out.append(dict(warehouse=r.warehouse, sku=r.sku, on_hand=r.on_hand, daily_demand=r.daily_demand,
                        cover_days=round(r.on_hand / r.daily_demand, 1), open_po=bool(r.open_po), supplier=r.po_supplier if r.open_po else "-",
                        days_to_arrival=r.po_days_left if r.open_po else None, p_po_late=p_late,
                        stockout_risk=round(risk, 3), expected_shortfall_units=round(short), suggested_order_qty=suggest))
    t = pd.DataFrame(out)
    t["level"] = np.where(t.stockout_risk >= 0.4, "High", np.where(t.stockout_risk >= 0.15, "Medium", "Low"))
    return t.sort_values("stockout_risk", ascending=False).reset_index(drop=True)
