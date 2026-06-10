# 🏠 House Price Prediction System

> End-to-end machine learning pipeline for predicting real estate prices in India using Random Forest — achieving **R² of 0.83** on 180,000+ property listings.

![Python]
![scikit-learn]
![Flask]
![Status]

---

## 📌 Overview

This project builds a complete ML pipeline to predict residential property prices across Indian cities. Starting from messy, unstructured real estate listings, the system cleans raw data, engineers predictive features, trains a tuned Random Forest model, and exposes predictions through a Flask REST API.

**Key result:** R² improved from **0.60 → 0.83** — a 38% accuracy gain — through systematic feature engineering and preprocessing.

---

## 📊 Dataset

| Property | Detail |
|----------|--------|
| Source | Indian Real Estate Listings |
| Size | ~180,000 records |
| Features | Location, price, area, floor, BHK, furnishing, amenities |
| Challenge | Unstructured price fields, inconsistent floor notations, high-cardinality categoricals |

> ⚠️ Raw dataset not included in this repo due to size. See `data/README.md` for download instructions.

---

## 🎯 Results

| Metric | Baseline | Final Model |
|--------|----------|-------------|
| R² Score | 0.60 | **0.83** |
| Improvement | — | **+38%** |
| Algorithm | Random Forest | Random Forest (tuned) |

---

## 🛠️ Key Techniques

- **Target Encoding** — handled high-cardinality categorical columns (city, locality) without exploding dimensionality
- **Log Transformation** — normalized skewed price distribution for stable model training
- **Ratio Feature Engineering** — constructed features like price-per-sqft, floor ratio
- **Outlier Handling** — removed and capped extreme values that degraded model performance
- **Field Parsing** — converted unstructured price strings and floor notations (e.g., `"3 out of 5"`) into clean numeric features
- **Cross-Validation** — 5-fold CV to ensure generalization and prevent overfitting
- **Hyperparameter Tuning** — optimized `n_estimators`, `max_depth`, `min_samples_split`

---

## 📁 Project Structure

```
house-price-prediction/
│
├── main.py                     # Full pipeline: preprocessing, training & evaluation
├── model.pkl                   # Saved trained Random Forest model
├── feature_columns.pkl         # Saved feature column names for inference
│
├── data/
│   └── README.md               # Dataset description & download instructions
│
├── requirements.txt
└── README.md
```

> 💡 `house_prices.csv` is not included in this repo due to size (~180K records). See `data/README.md` for the dataset source.

---

## ⚙️ How to Run

### 1. Clone the repo
```bash
git clone https://github.com/KananGoyal/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Download the dataset and place it in the root directory as `house_prices.csv`.
See `data/README.md` for source details.

### 4. Run the pipeline
```bash
python main.py
```
This will preprocess the data, train the Random Forest model, evaluate it, and save `model.pkl` and `feature_columns.pkl`.

---

## 📦 Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.10+ |
| ML | scikit-learn, Random Forest |
| Data | Pandas, NumPy |
| Visualization | Matplotlib |
| API | Flask *(in progress)* |
| Model Serialization | Pickle |

---

## 🚧 Roadmap

- [x] Data cleaning & preprocessing pipeline
- [x] Feature engineering (target encoding, log transform, ratios)
- [x] Model training with hyperparameter tuning
- [x] Evaluation with cross-validation (R² = 0.83)
- [x] Feature importance visualization
- [ ] Flask REST API for real-time predictions
- [ ] Frontend UI for property input
- [ ] Deployment on Render

---

## 👤 Author

**Kanan Goyal**
MCA Candidate — Jaypee Institute of Information Technology
[LinkedIn](https://linkedin.com/in/kanan-goyal34961b256) · [GitHub](https://github.com/KananGoyal)