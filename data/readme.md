# Dataset

The dataset used in this project is **not included in this repository** due to its size (~180,000 records).

## Download Instructions

1. Go to the Kaggle dataset page:
   **https://www.kaggle.com/datasets/juhibhojani/house-price**

2. Download `house_prices.csv`

3. Place it in the **root directory** of this project (same level as `main.py`)

```
house-price-prediction/
├── house_prices.csv     ← place it here
├── main.py
├── model.pkl
└── ...
```

---

## Dataset Details

| Property | Detail |
|----------|--------|
| Source | Kaggle — juhibhojani/house-price |
| File | house_prices.csv |
| Size | ~180,000 records |
| Type | Structured / Tabular |
| Task | Supervised Regression (Price Prediction) |

---

## Feature Description

| Column | Type | Description |
|--------|------|-------------|
| `Price` | String/Float | Listed price of the property (target variable; contains unstructured formats like "₹ 45 Lac") |
| `Location` | String | City/locality of the property (high-cardinality categorical) |
| `Area` | Float | Built-up area in square feet |
| `BHK` | Integer | Number of bedrooms, hall, and kitchen |
| `Floor` | String | Floor number (e.g., "3 out of 10") — required parsing |
| `Furnishing Status` | String | Furnished / Semi-Furnished / Unfurnished |
| `Amenities` | String | Available amenities (e.g., gym, parking, lift) |
| `Bathroom` | Integer | Number of bathrooms |
| `Parking` | Integer | Number of parking spots |
| `Status` | String | Ready to Move / Under Construction |

---

## Data Challenges Addressed

- **Unstructured Price Field** — prices stored as strings like `"₹ 45 Lac"` or `"2.1 Cr"` were parsed and converted to a unified numeric format
- **Floor Notation** — entries like `"3 out of 10"` were parsed into numeric floor number and total floors, then used to compute a floor ratio feature
- **High-Cardinality Categoricals** — location columns with 500+ unique values were handled using target encoding instead of one-hot encoding
- **Outliers** — extreme price values were identified and capped to prevent model distortion
- **Missing Values** — rows with critical missing fields were dropped; minor gaps were imputed

---

## Target Variable

| Property | Detail |
|----------|--------|
| Column | `Price` |
| Transformation | Log-transformed (`log1p`) to normalize skewed distribution |
| Final Metric | R² Score: **0.83** (baseline: 0.60) |