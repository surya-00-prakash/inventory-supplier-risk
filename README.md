# 📦 Inventory and Supplier Risk

**▶ [Try the live app](https://surya-inventory-supplier-risk.streamlit.app)**

Predicts which **purchase orders will arrive late** and which **products may run out of stock** before their order arrives, with a suggested reorder quantity.
Python, pandas, scikit-learn, Streamlit.

> **Data is simulated** (`src/generate_data.py`): 18,000 received purchase orders over 2 years, 8 suppliers, 4 warehouses (Ranchi, Hazaribagh, Dhanbad, Bokaro), 30 products, plus a stock snapshot for today. Orders stop 25 days before today so that every order has already arrived (otherwise the newest data would be missing the slowest, late orders). Replace the CSVs in `data/` with real purchase orders (same columns) to get real results.

## What it is used for
- **Stock-out watchlist:** for each warehouse and product, the chance the shelf runs empty before the order arrives, and how much to order when no order is placed yet.
- **Supplier scorecard:** late-delivery rate, average delay, and the trend over time for each supplier.
- **Check a purchase order:** the chance a new order arrives late, so the buyer can order earlier, split the order, or add safety stock.

## Method
1. **Late-delivery model.** Features are known when the order is placed: supplier, category, warehouse, quantity, promised lead time, month, monsoon and festival season, and the supplier's **recent performance** (its last 40 orders that had already arrived before this order was placed, so there is no leakage from the future). Order-size and fill values come from training rows only, and training orders that arrive after the cut date are dropped (purging).
2. **Honest testing.** Time-ordered split: oldest 64% train, next 16% validation (picks Logistic Regression or Gradient Boosting), latest 20% test (scored once). Compared with a simple baseline, "this supplier's average late rate".
3. **Calibration check.** When the model says 30%, about 30% of those orders should be late. The test shows the gap per group.
4. **Stock-out risk.** Monte Carlo simulation (3,000 runs per product): the order is late with the model's probability and then adds a random delay, demand varies around its average, and the risk is the share of runs where demand reaches the stock on hand before the order arrives.

## Results (test = latest 20% of orders, 31% of them late)
| Model | ROC-AUC | PR-AUC | Brier (lower is better) |
|---|---|---|---|
| **Gradient Boosting** (chosen on validation) | **0.69** | 0.53 | 0.193 |
| Logistic Regression | 0.69 | 0.54 | 0.192 |
| Baseline (supplier average) | 0.66 | 0.47 | 0.200 |

The two models are tied on the test set. The model is chosen on the validation slice, not the test set, so the test winner can differ slightly.

Delivery delays are partly random, so a modest AUC is realistic. Both models beat the baseline mainly because it uses each supplier's **recent** performance, monsoon and festival effects and order size.

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py   # simulated data -> data/
python src/train.py           # trains the model -> models/, reports/
streamlit run app.py
```
The data and model files are not stored in git. If they are missing, the app creates them on first start (about 20 seconds).

## Structure
```
app.py                  Streamlit app (4 tabs)
src/common.py           warehouses, suppliers, products
src/generate_data.py    simulated purchase orders and stock snapshot
src/features.py         features known at order time (recent supplier performance)
src/train.py            trains, validates and tests the late-delivery model
src/risk.py             stock-out risk simulation and suggested order quantity
reports/                metrics.json, supplier_scorecard.csv, model_check.png
```
