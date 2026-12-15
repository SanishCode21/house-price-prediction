# House Price Prediction - End-to-End ML Pipeline & Streamlit App (IITM MLP)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-brightgreen)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-orange)
![CatBoost](https://img.shields.io/badge/CatBoost-Boosting-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)

An end-to-end tabular machine learning project and interactive **Streamlit web application** built for the **IIT Madras BS in Data Science - Machine Learning Practice (MLP) Term 3, 2025 Kaggle Competition**. The pipeline predicts residential property prices (in ₹ Lakhs) across `10,000` training and `3,320` test listings through structured EDA, leak-free preprocessing, domain feature engineering, 7-model baseline benchmarking, hyperparameter tuning, weighted ensemble modeling, and `joblib` model deployment.

---

## Project Links

| Resource | Link |
| :--- | :--- |
| **GitHub Repository** | https://github.com/SanishCode21 |
| **LinkedIn Profile** | https://www.linkedin.com/in/sanish-k-163679289/ |
| **Kaggle Competition** | [Kaggle](https://www.kaggle.com/competitions/mlp-term-3-2025-kaggle-assignment-1) |
| **Final Executed Notebook** | [notebooks/house_price_prediction.ipynb](./notebooks/house_price_prediction.ipynb) |
| **Model Evaluation Report** | [reports/model_evaluation.md](./reports/model_evaluation.md) |
| **Streamlit Web App** | [app/streamlit_app.py](./app/streamlit_app.py) |

---

## Application Preview

The following screenshot shows the interactive Streamlit application
for residential house price prediction.

<p align="center">
  <img
    src="assets/hpp3.png"
    alt="House Price Prediction Streamlit Application"
    width="850"
  />
</p>

<p align="center">
  <img
    src="assets/hpp2.png"
    alt="House Price Prediction Streamlit Application"
    width="850"
  />
</p>

<p align="center">
  <img
    src="assets/hpp1.png"
    alt="House Price Prediction Streamlit Application"
    width="850"
  />
</p>

## Key Results at a Glance

- **Best Original-Scale Generalization (`R²`):** **Weighted Ensemble** (`0.20 Ridge + 0.40 LightGBM + 0.40 CatBoost`) achieved **`0.6551` R²** and **`0.3162` Log-RMSE** on the unclipped 20% validation set.
- **Best Single Model (`Log-RMSE`):** **Tuned XGBoost** achieved **`0.3147` Log-RMSE** (`0.8044` 5-fold CV R² on log-target, `30.29` Lakhs MAE).
- **Strongest Baseline (Winsorized Target):** **Random Forest** led 7 baseline regressors with **`0.7731` R²** and **`18.33` Lakhs MAE**.
- **Interactive Deployment:** Exported the full weighted ensemble + preprocessing pipeline via `joblib` (`house_price_model.joblib`) and built a clean Streamlit UI (`app/streamlit_app.py`) for real-time property price estimation with per-model breakdown.

For full evaluation tables, hyperparameters, and error analysis, see [`reports/model_evaluation.md`](./reports/model_evaluation.md).

---

## Repository Structure

```text
house-price-prediction/
│
├── app/
│   ├── streamlit_app.py          # Main Streamlit application
│   ├── config.py                 # Paths and application constants
│   │
│   ├── components/
│   │   ├── __init__.py
│   │   ├── styles.py             # CSS and page styling
│   │   └── footer.py             # Author information and social links
│   │
│   └── utils/
│       ├── __init__.py
│       ├── model_loader.py       # Load trained model bundle
│       ├── preprocessing.py     # Feature engineering and preprocessing
│       └── predictor.py          # Individual and ensemble predictions
│
├── models/
│   └── house_price_model.joblib
│
├── notebooks/
│   └── house_price_prediction.ipynb
│
├── assets/
│   └── streamlit-app.png         # Application screenshot
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## How the Project Works

The unified pipeline in [`notebooks/house_price_prediction.ipynb`](./notebooks/house_price_prediction.ipynb) runs end-to-end from raw CSV ingestion to a deployable model bundle:

1. **Data Inspection & Descriptive Statistics:** Profiles schemas, data types, non-null counts, and numerical summaries (including medians, histograms, and boxplots) across `10,000` training and `3,320` test rows.
2. **Leak-Free Data Cleaning:** Fits median (numerical) and mode (categorical) imputers strictly on training data, verifies zero duplicates, and quantifies outliers via the `1.5 × IQR` rule.
3. **Exploratory Data Analysis (EDA):** Visualizes target skewness (`median = 72` Lakhs, `max = 3,600` Lakhs), area-vs-price scaling, top 10 highest-priced localities, and bathroom count effects.
4. **7-Model Baseline Benchmark:** Evaluates Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, and SVR on standardized, label-encoded features.
5. **Domain Feature Engineering & Transformation (`320` Features):** Extracts `bhk`, engineers `bath_per_bhk`, `sqft_per_bhk`, and `is_ready_to_move` (excluding target-derived ratios to prevent leakage), groups rare locations (`< 10` occurrences → `"Other"`), one-hot encodes categoricals, log-transforms `5` skewed numerical columns, and trains on `y_log = np.log1p(price)`.
6. **Hyperparameter Tuning (`RandomizedSearchCV`):** Tunes Random Forest, XGBoost, and LightGBM via cross-validation and compares original-scale performance (`np.expm1`).
7. **Weighted Ensemble & `joblib` Serialization:** Blends **Ridge (20%) + LightGBM (40%) + CatBoost (40%)**, retrains on 100% of training data, validates `submission.csv`, and exports the complete inference bundle (`house_price_model.joblib`) for Streamlit.

---

## Tools & Technologies Used

| Category | Tools / Libraries |
| :--- | :--- |
| **Language & Environment** | Python 3.10+, Jupyter Notebook, Kaggle Notebooks |
| **Data Manipulation** | `pandas`, `numpy`, `scipy` |
| **Visualization** | `matplotlib`, `seaborn` |
| **Machine Learning** | `scikit-learn`, `LightGBM`, `XGBoost`, `CatBoost` |
| **Model Serialization & App** | `joblib`, `Streamlit` |

---

## How to Run the Project

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/SanishCode21/house-price-prediction.git
cd house-price-prediction-mlp-iitm
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt

Ensure the exported model bundle is available at:

models/house_price_model.joblib

```

### 2. Export the Trained Model Bundle (`house_price_model.joblib`)

- Open [`notebooks/house_price_prediction.ipynb`](./notebooks/house_price_prediction.ipynb) on Kaggle (or locally after placing the CSVs in `datasets/` and setting `DATA_DIR = "../datasets"`).
- Run through **Section 11** to generate and download `house_price_model.joblib`.
- Place the downloaded file into the `models/` folder:
  ```text
  models/house_price_model.joblib
  ```

### 3. Launch the Streamlit Web App

```bash
streamlit run app/streamlit_app.py
```

Open the local URL shown in your terminal (default `http://localhost:8501`), enter property details (location, area type, availability, BHK size, square footage, bathrooms, balconies), and click **Predict House Price** to view the ensemble price estimate, price per sq. ft., and individual model breakdown.

---

## Future Improvements

- **K-Fold Out-of-Fold (OOF) Stacking:** Replace the single 80/20 holdout blend with 5-Fold CV OOF predictions and incorporate tuned XGBoost into the ensemble.
- **Out-of-Fold Target Encoding for `location`:** Retain granular neighborhood signals for mid-frequency localities without expanding one-hot sparsity.
- **SHAP Explainability in Streamlit:** Display live per-prediction SHAP feature contributions inside the web app.
- **Cloud Deployment & CI/CD:** Deploy `app/streamlit_app.py` to Streamlit Community Cloud or Hugging Face Spaces with automated unit tests.

---

## Author

**Sanish Kumar** - IIT Madras BS in Data Science  

Connect on LinkedIn: https://www.linkedin.com/in/sanish-k-163679289/

Explore more projects on GitHub : https://github.com/SanishCode21
