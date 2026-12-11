# 🚚 Seller (Supplier) Risk (real Olist data)

**▶ [Try the live app](https://surya-inventory-supplier-risk.streamlit.app)** · by Surya Prakash

Finds which sellers on a marketplace hand parcels to the carrier late, and predicts which new orders are at risk. Built on **real data**: about 99,000 seller shipments from Olist, a Brazilian online marketplace (2016-2018, CC BY-NC-SA 4.0). Python, pandas, scikit-learn, Streamlit. The raw CSVs are not stored here (see `data/raw/README.md`).

## Question
Each order gives the seller a deadline (`shipping_limit_date`). Did the seller hand the parcel to the carrier after it? That is the supplier-reliability problem, measured on real data. (An earlier version of this repo used simulated stock-out data, which I replaced.)

## Method
- Label: hand-off to the carrier after the deadline (5.7% of 98,986 seller-orders, 2,977 sellers).
- **Leak-free seller history:** each order uses only the seller's record from the 120 days before the order was placed, counting only shipments already handed over by then.
- Time-ordered split: train on orders before March 2018 whose outcome was already known at that date, test on May 2018 onwards (26,011 orders).
- Models: logistic regression and gradient boosting.

## Results on future orders
| Model | ROC-AUC | PR-AUC | Share of late hand-offs found in riskiest 10% |
|---|---|---|---|
| Base rate | 0.50 | 0.047 | 10% |
| Logistic regression | 0.616 | 0.083 | 24.8% |
| **Gradient boosting** | **0.641** | 0.084 | 22.2% |

Better than chance (about 2x in the top 10%) but modest. I report it as it is.

## Limits
- Hand-off is a seller behaviour, not a stock-out. The data has no inventory levels.
- Seller identifiers are anonymised and shortened in the scorecard.
- Brazil 2016-2018, observational. The scorecard shows who is late, not why.

## Run it
```bash
pip install -r requirements.txt
# download the Olist CSVs into data/raw/ (see data/raw/README.md)
python src/build.py
streamlit run app.py
```
