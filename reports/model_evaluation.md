# Model Evaluation Report - House Price Prediction (IITM MLP)

**Competition:** [MLP Term 3 2025 Kaggle Assignment 1](https://www.kaggle.com/competitions/mlp-term-3-2025-kaggle-assignment-1)  
**Primary Notebook:** [`notebooks/house_price_prediction.ipynb`](../notebooks/house_price_prediction.ipynb)  
**Deployment App:** [`app/streamlit_app.py`](../app/streamlit_app.py)  
**Validation Strategy:** 80/20 Train-Validation Split (`random_state=42`) + 3-Fold / 5-Fold Cross-Validation for Hyperparameter Tuning  

---

## 1. Executive Summary

Across three iterative modeling stages—7 baseline regressors, hyperparameter-tuned tree models, and a multi-family weighted ensemble-combining linear regularization with leaf-wise and symmetric gradient boosting produced the strongest overall generalization on unclipped property prices:

- **Weighted Ensemble (`0.20 Ridge + 0.40 LightGBM + 0.40 CatBoost`)** achieved the highest original-scale **$R^2$ (`0.6551`)** alongside **`0.3162` Log-RMSE**, and was selected as the production model exported via `joblib` for the Streamlit application.
- **Tuned XGBoost** achieved the lowest single-model **Log-RMSE (`0.3147`)**, **`0.8044` 5-fold CV $R^2$** on log-prices, and **`30.29` Lakhs MAE** on unclipped validation prices.
- Enforcing strict **leak-free preprocessing** (fitting imputers, scalers, and rare-location thresholds solely on training data and excluding target-derived ratios like `price_per_sqft`) ensured reliable generalization across both Kaggle test data and live app inference.

---

## 2. Dataset & Data Quality Profile

| Attribute | Training Set | Test Set |
| :--- | :---: | :---: |
| **Rows** | `10,000` | `3,320` |
| **Columns** | `9` (8 features + `price`) | `8` (features only) |
| **Exact Duplicate Rows** | `0` | `0` |
| **Missing: `location`** | `1` | `0` |
| **Missing: `size`** | `13` | `3` |
| **Missing: `total_sqft`** | `33` | `13` |
| **Missing: `bath`** | `64` | `9` |
| **Missing: `balcony`** | `475` | `134` |

### Target (`price`, in Lakhs) & Outlier Profile (`1.5 × IQR` Rule on Train)

- **Target Distribution:** Min `8.00` | 25th pct `50.00` | Median `72.00` | Mean `113.28` | 75th pct `120.00` | Max `3,600.00` | Std `151.80`.
- **Detected IQR Outliers:** `total_sqft` (`900`), `bath` (`781`), `balcony` (`0`), `price` (`966`).
- Because `price` is strongly right-skewed, advanced models were trained on `y_log = np.log1p(price)` rather than discarding legitimate luxury listings.

---

## 3. Stage 1: Baseline Model Benchmark (7 Algorithms)

Evaluated on the cleaned, label-encoded, Winsorized dataset (`8,000` train / `2,000` validation rows, `7` base features):

| Rank | Model | MAE (Lakhs) | RMSE (Lakhs) | $R^2$ Score |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **Random Forest** | **18.33** | **28.45** | **0.7731** |
| 2 | Gradient Boosting | 20.36 | 28.83 | 0.7670 |
| 3 | Decision Tree (`max_depth=10`) | 20.92 | 31.74 | 0.7177 |
| 4 | Linear Regression | 24.22 | 33.20 | 0.6910 |
| 5 | Lasso Regression (`alpha=0.001`) | 24.22 | 33.20 | 0.6910 |
| 6 | Ridge Regression (`alpha=1.0`) | 24.22 | 33.20 | 0.6910 |
| 7 | Support Vector Regressor (RBF) | 23.00 | 36.00 | 0.6368 |

---

## 4. Stage 2: Feature Engineering & Hyperparameter Tuning

Starting from raw unclipped data (`10,000` train / `3,320` test), the pipeline engineered `bhk`, `bath_per_bhk`, `sqft_per_bhk`, and `is_ready_to_move`, grouped rare locations (`< 10` occurrences → `"Other"`), one-hot encoded categoricals into **`320` aligned features**, log-transformed `5` right-skewed numerical features, and trained on `np.log1p(price)`.

### Best Hyperparameters Found (`RandomizedSearchCV`)

| Model | CV Strategy | Best CV $R^2$ (Log-Target) | Best Hyperparameters |
| :--- | :---: | :---: | :--- |
| **XGBoost** | 5-Fold (`n_iter=10`) | **0.8044** | `n_estimators=700`, `max_depth=5`, `learning_rate=0.1`, `subsample=0.9` |
| **LightGBM** | 3-Fold (`n_iter=5`) | 0.7840 | `n_estimators=300`, `num_leaves=31`, `max_depth=10`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8` |
| **Random Forest** | 5-Fold (`n_iter=10`) | 0.7829 | `n_estimators=300`, `max_depth=20`, `min_samples_split=10`, `min_samples_leaf=1` |

### Validation Performance on Unclipped Original Price Scale (`np.expm1`)

| Rank | Model | Log-RMSE | MAE (Lakhs) | RMSE (Lakhs) | $R^2$ (Original Scale) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **XGBoost (Tuned)** | **0.3147** | **30.29** | **82.47** | **0.6207** |
| 2 | LightGBM (Tuned) | 0.3338 | 32.87 | 83.81 | 0.6084 |
| 3 | Gradient Boosting (Default) | 0.3475 | 34.46 | 94.03 | 0.5070 |
| 4 | Random Forest (Tuned) | 0.3466 | 33.55 | 99.23 | 0.4510 |

---

## 5. Stage 3: Weighted Ensemble Evaluation

Blending a regularized linear model (**Ridge**) with two gradient-boosted tree architectures (**LightGBM** with early stopping at iteration `307`, and **CatBoost** with best iteration `998`):

| Rank | Model | Log-RMSE | $R^2$ (Original Scale) |
| :---: | :--- | :---: | :---: |
| 1 | **Weighted Ensemble (`0.20 Ridge + 0.40 LGB + 0.40 CatBoost`)** | **0.3162** | **0.6551** |
| 2 | CatBoost Regressor (`depth=6`, `lr=0.05`) | 0.3166 | 0.6302 |
| 3 | LightGBM (`early_stopping=50`, `best_iter=307`) | 0.3323 | 0.6146 |
| 4 | Ridge Regression (`alpha=1.0`) | 0.3463 | 0.5740 |

Blending improved original-scale $R^2$ by **`+2.49` percentage points** over CatBoost alone and **`+3.44` percentage points** over tuned XGBoost.

---

## 6. Submission Verification & Model Deployment (`joblib` + Streamlit)

- **Kaggle Submission (`submission.csv`):** `(3320, 2)` rows, `0` nulls, exact ID alignment (`True`), predicted price range `15.22` – `1,001.49` Lakhs (median `70.10` Lakhs vs. training median `72.00` Lakhs).
- **Artifact Serialization (Notebook Section 11):** Exports a single compressed `house_price_model.joblib` bundle containing `ridge_full`, `lgb_full`, `cat_full`, ensemble weights, `full_imputer`, `full_scaler`, `feature_columns`, `frequent_locs`, `skewed_cols`, `cat_cols`, and UI dropdown vocabularies, verified via a round-trip `joblib.load` smoke test.
- **Interactive Inference (`app/streamlit_app.py`):** Caches the `joblib` bundle via `@st.cache_resource`, mirrors all training-time transformations identically to prevent train/serve skew, and outputs the estimated price in ₹ Lakhs (and ₹ Crores when ≥ 100 L), price per sq. ft., and an expandable per-model breakdown.
