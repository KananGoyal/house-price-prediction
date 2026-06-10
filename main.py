import pandas as pd
import re
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import pickle
df = pd.read_csv("house_prices.csv")

# ── Price ──────────────────────────────────────────────
def convert_price(x):
    if pd.isna(x): return None
    x = str(x)
    if "Cr" in x:  return float(x.replace("Cr","").strip()) * 10000000
    elif "Lac" in x: return float(x.replace("Lac","").strip()) * 100000
    return None

df = df.dropna(subset=["Price (in rupees)"])
df["Amount(in rupees)"] = df["Amount(in rupees)"].apply(convert_price)

# ── Area ───────────────────────────────────────────────
def convert_area(x):
    if pd.isna(x): return None
    x = str(x).replace(",", "")
    if "sqft" in x: return float(x.replace("sqft","").strip())
    return None

df["Carpet Area"] = df["Carpet Area"].apply(convert_area)
df["Super Area"]  = df["Super Area"].apply(convert_area)

# Fill missing Carpet Area from Super Area
df["Carpet Area"] = df["Carpet Area"].fillna(df["Super Area"])
df = df.drop("Super Area", axis=1)
df = df.dropna(subset=["Amount(in rupees)", "Carpet Area"])

# ── Bathroom / Balcony ─────────────────────────────────
df["Bathroom"] = pd.to_numeric(df["Bathroom"], errors="coerce")
df["Bathroom"] = df["Bathroom"].fillna(df["Bathroom"].median())
df["Balcony"]  = pd.to_numeric(df["Balcony"], errors="coerce")
df["Balcony"]  = df["Balcony"].fillna(0)

# ── Floor ──────────────────────────────────────────────
def extract_floor(x):
    if pd.isna(x): return None
    x = str(x)
    if "out of" in x:
        floor, total = x.split("out of")
        floor = floor.strip()
        if floor.lower() == "ground": return 0
        try:
            return int(floor)
        except: return None
    return None

def extract_total_floors(x):
    if pd.isna(x): return None
    x = str(x)
    if "out of" in x:
        try: return int(x.split("out of")[1].strip())
        except: return None
    return None

df["Floor"]        = df["Floor"].apply(extract_floor)
df["Total_Floors"] = df["Floor"].apply(extract_total_floors)   # NEW feature

# ── BHK ────────────────────────────────────────────────
def extract_bhk(x):
    if pd.isna(x): return None
    match = re.search(r'(\d+)\s*BHK', str(x))
    return int(match.group(1)) if match else None

df["BHK"] = df["Title"].apply(extract_bhk)
df["BHK"] = df["BHK"].fillna(df["BHK"].median())
df = df.drop("Title", axis=1)

# ── Car Parking ────────────────────────────────────────
def extract_parking(x):
    if pd.isna(x): return 0
    num = ''.join([c for c in str(x) if c.isdigit()])
    return int(num) if num else 0

df["Car Parking"] = df["Car Parking"].apply(extract_parking)

# ── 🔑 LOCATION — Target Encode (city) ────────────────
df["location"] = df["location"].fillna("unknown").str.lower().str.strip()
location_mean  = df.groupby("location")["Amount(in rupees)"].mean()
df["location_price_encoded"] = df["location"].map(location_mean)   # NEW

# ── 🔑 SOCIETY — Target Encode (neighborhood) ─────────
df["Society"] = df["Society"].fillna("unknown").str.lower().str.strip()
society_mean  = df.groupby("Society")["Amount(in rupees)"].mean()
df["society_price_encoded"] = df["Society"].map(society_mean)      # NEW
df = df.drop("Society", axis=1)

# ── Overlooking — extract useful flags ────────────────
df["has_park_view"]     = df["overlooking"].str.contains("Garden|Park", na=False).astype(int)
df["has_main_road"]     = df["overlooking"].str.contains("Main Road",   na=False).astype(int)
df["has_pool_view"]     = df["overlooking"].str.contains("Pool",        na=False).astype(int)
df = df.drop("overlooking", axis=1)

# ── Categorical Encoding ───────────────────────────────
for col in ["Furnishing", "facing", "Ownership"]:
    df[col] = df[col].fillna("Unknown")
df = pd.get_dummies(df, columns=["Furnishing", "facing", "Ownership"], drop_first=True)

# ── Drop remaining useless columns ────────────────────
df = df.drop(columns=["Description", "Transaction", "Status",
                       "Dimensions", "Plot Area", "Price (in rupees)",
                       "location", "Index"], errors="ignore")
df = df.drop_duplicates()

# ── Outlier Filtering ──────────────────────────────────
df = df[df["Carpet Area"]          < 5000]
df = df[df["Car Parking"]          < 5]
df = df[df["Amount(in rupees)"]    < 5e7]
df = df[df["Floor"]                < 40]
df = df[df["Balcony"]              < 4]
df = df[df["BHK"]                  < 6]

# ── 🔑 NEW Engineered Features ────────────────────────
df["price_per_sqft_area"]    = df["Carpet Area"] / (df["BHK"] + 1)
df["bathroom_to_bhk"]        = df["Bathroom"] / df["BHK"]
df["is_high_floor"]          = (df["Floor"] >= 10).astype(int)

# ── Train/Test Split ───────────────────────────────────
X = df.drop("Amount(in rupees)", axis=1)
y = df["Amount(in rupees)"]
X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ── 🔑 Log Transform Target ────────────────────────────
y_train_log = np.log1p(y_train)

# ── Model ──────────────────────────────────────────────
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train_log)

# ── Evaluate ───────────────────────────────────────────
y_pred = np.expm1(model.predict(X_test))
print("R² Score:", r2_score(y_test, y_pred))
with open("model.pkl","wb") as f:
    pickle.dump(model,f)
with open ("feature_columns.pkl", "wb") as f:
    pickle.dump(list(X.columns),f)
print("Model saved successfully!")
print("Features:",list(X.columns))

