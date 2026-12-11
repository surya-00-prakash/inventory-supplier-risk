"""Shared settings: paths, warehouses, suppliers and products of the simulated supply chain."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
for _p in (DATA, MODELS, REPORTS): _p.mkdir(exist_ok=True)      # empty folders are not stored in git

# warehouse: (demand scale, remoteness effect on lateness)
WAREHOUSES = {"Ranchi": (1.3, 0.0), "Hazaribagh": (1.0, 0.15), "Dhanbad": (0.9, 0.05), "Bokaro": (0.8, 0.25)}

# supplier: (base lateness in the logistic scale, usual promised lead time in days)
SUPPLIERS = {"Shree Agro": (-0.9, 5), "Metro FMCG": (-0.4, 6), "Bharat Foods": (0.0, 7), "Eastern Packaging": (0.3, 8),
             "Kisan Staples": (0.6, 6), "Sunrise Beverages": (0.9, 9), "Delta Home Care": (-0.2, 10), "Apex Snacks": (1.0, 7)}

# category: (products, daily demand per warehouse for a typical product)
CATEGORIES = {"Staples": (["Atta 5kg", "Rice 5kg", "Sugar 1kg", "Dal 1kg", "Salt 1kg"], 60),
              "Dairy": (["Milk 1L", "Curd 400g", "Paneer 200g", "Butter 100g", "Ghee 500ml"], 90),
              "Snacks": (["Chips", "Biscuits", "Namkeen", "Instant noodles", "Cookies"], 70),
              "Beverages": (["Cold drink 750ml", "Juice 1L", "Tea 250g", "Coffee 100g", "Energy drink"], 50),
              "Home care": (["Detergent 1kg", "Dishwash 500ml", "Floor cleaner", "Toilet cleaner", "Soap 4 pack"], 35),
              "Packaged food": (["Pasta 500g", "Ketchup 500g", "Jam 400g", "Cooking oil 1L", "Spice mix"], 45)}
SKU_CATEGORY = {sku: cat for cat, (skus, _) in CATEGORIES.items() for sku in skus}
