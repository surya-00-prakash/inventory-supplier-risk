"""Inventory and Supplier Risk app.
USE: (1) see which suppliers deliver late, (2) check how likely a purchase order is to arrive late,
     (3) see which products may run out of stock before their order arrives, and how much to reorder.
Run: streamlit run app.py"""
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import CATEGORIES, SUPPLIERS, WAREHOUSES  # noqa: E402
from risk import late_probability, stockout_table  # noqa: E402

st.set_page_config(page_title="Inventory and Supplier Risk | Surya Prakash", page_icon="📦", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.5rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#1e3a8a,#3b82f6);color:#fff;padding:18px 24px;border-radius:14px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.7rem;color:#fff}.hero p{margin:4px 0 0;opacity:.9}
div[data-testid=stMetric]{background:#eff6ff;border:1px solid #bfdbfe;border-radius:12px;padding:10px 14px}
div[data-testid=stMetric] *{color:#1e3a8a!important}
button[data-baseweb=tab]{font-size:1rem;font-weight:600}
</style>
<div class="hero"><h1>📦 Inventory and Supplier Risk</h1>
<p>Which suppliers deliver late, and which products may run out before their order arrives. Trained on simulated data.</p></div>""",
unsafe_allow_html=True)

def run(script):
    """Run a script from src/ (creates the data or retrains the model when files are missing)."""
    subprocess.run([sys.executable, str(ROOT / "src" / script)], check=True, cwd=ROOT / "src")

@st.cache_resource
def load_all():
    if not (ROOT / "data" / "purchase_orders.csv").exists(): run("generate_data.py")
    try:                                   # a model saved by another scikit-learn version fails to load: retrain
        M = joblib.load(ROOT / "models" / "late_model.joblib")
    except Exception:
        run("train.py"); M = joblib.load(ROOT / "models" / "late_model.joblib")
    if not (ROOT / "reports" / "supplier_scorecard.csv").exists(): run("train.py")
    po = pd.read_csv(ROOT / "data" / "purchase_orders.csv", parse_dates=["order_date", "arrival_date"])
    snap = pd.read_csv(ROOT / "data" / "stock_snapshot.csv")
    return M, po, snap, pd.read_csv(ROOT / "reports" / "supplier_scorecard.csv")

M, po, snap, score = load_all()
tab1, tab2, tab3, tab4 = st.tabs(["🚨 Stock-out watchlist", "🏭 Supplier scorecard", "🔮 Check a purchase order", "🎯 Model accuracy"])

# ---------- Tab 1: which products may run out, and how much to order ----------
with tab1:
    wh = st.selectbox("Warehouse", ["All"] + list(WAREHOUSES))
    t = stockout_table(M, snap if wh == "All" else snap[snap.warehouse == wh].reset_index(drop=True))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🔴 High risk", int((t.level == "High").sum())); k2.metric("🟠 Medium risk", int((t.level == "Medium").sum()))
    k3.metric("🟢 Low risk", int((t.level == "Low").sum())); k4.metric("🛒 Need a new order", int((~t.open_po & (t.stockout_risk >= .15)).sum()))
    st.caption("Risk = chance the shelf runs empty before the order arrives. It uses the supplier's late-delivery chance and normal demand swings. "
               "Suggested qty is for products with no order placed: demand until arrival plus 3 days of safety stock.")
    show = t.assign(stockout_risk=(t.stockout_risk * 100).round(0), p_po_late=(t.p_po_late * 100).round(0))
    show = show.rename(columns={"stockout_risk": "stock-out risk %", "p_po_late": "order late chance %"})
    icon = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}
    show["level"] = show.level.map(icon)
    show = show[["level", "warehouse", "sku", "on_hand", "cover_days", "stock-out risk %", "open_po", "supplier", "days_to_arrival",
                 "order late chance %", "suggested_order_qty", "expected_shortfall_units", "daily_demand"]]
    st.dataframe(show, hide_index=True, height=520)

# ---------- Tab 2: supplier performance ----------
with tab2:
    s = score.sort_values("late_rate", ascending=False)
    st.bar_chart(s.set_index("supplier").late_rate.mul(100).rename("late deliveries %"))
    st.dataframe(s.assign(late_rate=(s.late_rate * 100).round(1), last_90d_late_rate=(s.last_90d_late_rate * 100).round(1))
                 .rename(columns={"late_rate": "late %", "last_90d_late_rate": "late % (last 90 days)", "avg_delay_when_late": "avg days late (when late)"}),
                 hide_index=True)
    pick = st.selectbox("Monthly late rate for", list(SUPPLIERS))
    m = po[po.supplier == pick].groupby(po.order_date.dt.to_period("M")).late.mean().mul(100)
    m.index = m.index.astype(str)
    st.line_chart(m.rename("late deliveries %"))

# ---------- Tab 3: one new purchase order ----------
with tab3:
    c1, c2 = st.columns(2)
    sup = c1.selectbox("Supplier", list(SUPPLIERS)); cat = c2.selectbox("Product category", list(CATEGORIES))
    ware = c1.selectbox("Delivery to", list(WAREHOUSES), key="po_wh"); qty = c2.number_input("Order quantity (units)", 50, 50000, 1500, 50)
    promised = c1.slider("Promised lead time (days)", 2, 14, 7); month = c2.slider("Month of ordering", 1, 12, 12)
    p = late_probability(M, sup, cat, ware, qty, promised, month)
    avg = float(score.loc[score.supplier == sup, "late_rate"].iloc[0])
    level = "High" if p >= 0.4 else "Medium" if p >= 0.25 else "Low"
    k1, k2, k3 = st.columns(3)
    k1.metric("⏱️ Chance of arriving late", f"{p:.0%}"); k2.metric("📊 Supplier average", f"{avg:.0%}"); k3.metric("⚠️ Risk", level)
    if level != "Low": st.info("Ideas: order earlier, ask for a firm date, split the order with a second supplier, or keep extra safety stock.")
    if month in (6, 7, 8, 9, 10, 11): st.caption("Monsoon and festival months raise delivery delays in this data.")

# ---------- Tab 4: model accuracy ----------
with tab4:
    me = M["metrics"]
    st.write(f"Tested on the latest 20% of purchase orders, never used for training. Chosen model: **{me['chosen_model']}**. "
             f"{me['test_late_rate']:.0%} of test orders were late. ROC-AUC: 0.5 = guessing, 1.0 = perfect.")
    rows = {k: v for k, v in me.items() if isinstance(v, dict) and "ROC_AUC" in v}
    st.dataframe(pd.DataFrame(rows).T)
    st.caption(f"Calibration: when the model says 30% late, about 30% really arrive late. Largest gap in any group: {me['calibration']['max_gap']:.0%}.")
    img = ROOT / "reports" / "model_check.png"
    if img.exists(): st.image(str(img))
