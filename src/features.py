"""Features known at the moment a purchase order is placed (no future information)."""
import numpy as np
import pandas as pd

WINDOW = 40                       # how many of the supplier's latest received orders count as "recent performance"
CAT = ["supplier", "category", "warehouse"]
NUM = ["qty", "promised_days", "monsoon", "festival", "month", "recent_late_rate", "recent_avg_delay", "qty_vs_usual"]

def recent_performance(history, supplier, as_of):
    """Late rate and average delay of the supplier's last WINDOW orders that had ALREADY ARRIVED before `as_of`."""
    h = history[(history.supplier == supplier) & (history.arrival_date <= as_of)].sort_values("arrival_date").tail(WINDOW)
    if h.empty: return np.nan, np.nan
    return float(h.late.mean()), float((h.actual_days - h.promised_days).clip(lower=0).mean())

def add_features(po):
    """Adds the recent-performance columns to every PO using only orders received before it was placed."""
    po = po.sort_values("order_date").reset_index(drop=True).copy()
    rate, delay = np.full(len(po), np.nan), np.full(len(po), np.nan)
    for s, g in po.groupby("supplier"):
        arr = g.sort_values("arrival_date")
        a_dates = arr.arrival_date.values
        c_late = np.concatenate([[0], np.cumsum(arr.late.values)])
        c_delay = np.concatenate([[0], np.cumsum((arr.actual_days - arr.promised_days).clip(lower=0).values)])
        k = np.searchsorted(a_dates, g.order_date.values, side="right")   # orders already received at order time
        lo = np.maximum(k - WINDOW, 0); n = k - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            rate[g.index] = np.where(n > 0, (c_late[k] - c_late[lo]) / n, np.nan)
            delay[g.index] = np.where(n > 0, (c_delay[k] - c_delay[lo]) / n, np.nan)
    po["recent_late_rate"], po["recent_avg_delay"] = rate, delay
    po["month"] = po.order_date.dt.month
    return po

def usual_qty(ref):
    """Typical order size per warehouse and category, measured on `ref` (training rows only, so nothing leaks from the test period)."""
    return {f"{w}|{c}": float(v) for (w, c), v in ref.groupby(["warehouse", "category"]).qty.median().items()}

def add_qty_ratio(df, usual):
    """Order size compared with the usual size. Training and the app both use this one function."""
    ref = (df.warehouse + "|" + df.category).map(usual)
    return df.assign(qty_vs_usual=(df.qty / ref.fillna(df.qty)).round(2))
