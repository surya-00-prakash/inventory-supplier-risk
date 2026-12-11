import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Seller Risk | Surya Prakash", page_icon="🚚", layout="wide")
st.title("🚚 Seller (Supplier) Risk")
st.caption("Real data: about 99,000 seller shipments from Olist, a Brazilian online marketplace (2016-2018). Which sellers and orders are likely to hand the parcel to the carrier late?")


@st.cache_resource
def load():
    return joblib.load("models/seller_model.joblib"), json.load(open("models/metrics.json")), pd.read_csv("reports/seller_scorecard.csv")


model, M, sc = load()
t1, t2, t3 = st.tabs(["Seller scorecard", "Check an order", "Model and findings"])
with t1:
    st.write(f"{M['sellers']:,} sellers, {M['rate']:.1%} of shipments handed to the carrier after the seller's own deadline. Sellers with at least 30 orders, riskiest first.")
    state = st.multiselect("Filter by seller state", sorted(sc.state.unique()))
    st.dataframe(sc[sc.state.isin(state)] if state else sc, hide_index=True, height=420)
    st.image("reports/late_handoff_by_month.png")
with t2:
    st.write("Enter an order and the seller's recent record to get the chance the hand-off is late.")
    a, b = st.columns(2)
    allow = a.slider("Days the seller is given to ship", 0.2, 15.0, float(M["allow_median"]), 0.2)
    rate = b.slider("Seller's late rate over the last 120 days (%)", 0, 100, 5)
    n120 = a.number_input("Seller's orders in the last 120 days", 0, 2000, 50)
    price = b.number_input("Order value (R$)", 5.0, 3000.0, 120.0)
    weight = a.number_input("Total weight (g)", 50, 40000, 1000)
    items = b.selectbox("Items", [1, 2, 3, 4], index=0)
    cat = a.selectbox("Category", M["cats"], index=M["cats"].index("health_beauty") if "health_beauty" in M["cats"] else 0)
    sstate = b.selectbox("Seller state", M["states"], index=M["states"].index("SP") if "SP" in M["states"] else 0)
    hour = a.slider("Hour order placed", 0, 23, 14)
    dow = b.selectbox("Weekday", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    x = pd.DataFrame([{"cat": cat, "seller_state": sstate, "allowance_days": allow, "approval_hours": 1.0, "price": price, "weight": weight, "n_items": items,
                       "dow": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(dow), "hour": hour,
                       "seller_late_rate_120d": rate / 100, "seller_orders_120d": n120}])
    p = float(model.predict_proba(x)[0, 1])
    st.subheader(f"Chance of a late hand-off: {p:.0%}")
    st.caption(f"Average across all shipments: {M['rate']:.1%}.")
with t3:
    r = M["results"]
    st.write(f"Trained on orders before March 2018, tested on {M['test_n']:,} orders from May 2018 on (the future). 'Top 10% capture' is the share of all late hand-offs found by checking only the riskiest 10% of orders.")
    st.dataframe(pd.DataFrame(r).T, height=180)
    st.write("Late hand-off rate by the time the seller is given to ship:")
    st.dataframe(pd.Series(M["rate_by_allowance"], name="late rate").to_frame().style.format("{:.1%}"))
    st.write("Honest summary: the model is better than chance but modest. The seller's own recent late rate is the useful signal; the shipping window alone is not (see the table above).")
