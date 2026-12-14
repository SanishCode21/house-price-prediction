"""
Streamlit Web Application — House Price Prediction (IITM MLP)
Loads the exported Weighted Ensemble bundle (`models/house_price_model.joblib`)
and predicts residential property prices in ₹ Lakhs.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Page Configuration & Minimal Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Predictor | IITM MLP",
    page_icon="🏠",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
            color: #ffffff;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #cbd5e1;
        }
        .result-card {
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
            border-left: 6px solid #059669;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .result-label {
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #065f46;
            margin-bottom: 0.25rem;
        }
        .result-value {
            font-size: 2.1rem;
            font-weight: 800;
            color: #064e3b;
            margin: 0;
        }
        .result-sub {
            font-size: 0.92rem;
            color: #047857;
            margin-top: 0.3rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Resolve model path relative to project root (works from root or `app/`)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"


@st.cache_resource(show_spinner="Loading trained ensemble model...")
def load_model_bundle(path: Path) -> dict:
    """Load the serialized joblib model & preprocessing bundle once per session."""
    return joblib.load(path)


def preprocess_input(user_input: dict, bundle: dict) -> np.ndarray:
    """Apply the exact notebook feature engineering & preprocessing pipeline."""
    df = pd.DataFrame([user_input])

    # 1. Domain feature engineering (mirrors Section 7 of the notebook)
    df["bhk"] = df["size"].astype(str).str.extract(r"(\d+)").astype(float)
    df["bath_per_bhk"] = df["bath"] / (df["bhk"] + 1.0)
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"].replace(0, np.nan)
    df["is_ready_to_move"] = (df["availability"] == "Ready To Move").astype(int)

    # 2. Rare location grouping using training vocabulary
    frequent_locs = set(bundle["frequent_locs"])
    df["location"] = (
        df["location"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .apply(lambda loc: loc if loc in frequent_locs else "Other")
    )

    # 3. Fill missing categoricals & one-hot encode
    cat_cols = bundle["cat_cols"]
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    # 4. Align strictly to training feature columns
    df_aligned = df_encoded.reindex(columns=bundle["feature_columns"], fill_value=0)

    # 5. Log-transform skewed numerical features
    for col in bundle["skewed_cols"]:
        if col in df_aligned.columns:
            df_aligned[col] = np.log1p(np.maximum(df_aligned[col].astype(float), 0.0))

    # 6. Impute & scale with fitted training transformers
    x_imputed = bundle["imputer"].transform(df_aligned)
    x_scaled = bundle["scaler"].transform(x_imputed)
    return x_scaled


def predict_price(user_input: dict, bundle: dict) -> dict:
    """Generate weighted ensemble and individual model predictions (in ₹ Lakhs)."""
    x_scaled = preprocess_input(user_input, bundle)
    models = bundle["models"]
    weights = bundle["weights"]

    ridge_log = float(models["ridge"].predict(x_scaled)[0])
    lgb_log = float(models["lightgbm"].predict(x_scaled)[0])
    cat_log = float(models["catboost"].predict(x_scaled)[0])

    ensemble_log = (
        weights["ridge"] * ridge_log
        + weights["lightgbm"] * lgb_log
        + weights["catboost"] * cat_log
    )

    return {
        "ensemble": float(np.expm1(ensemble_log)),
        "ridge": float(np.expm1(ridge_log)),
        "lightgbm": float(np.expm1(lgb_log)),
        "catboost": float(np.expm1(cat_log)),
    }


def main() -> None:
    # Header Banner
    st.markdown(
        """
        <div class="main-header">
            <h1>🏠 House Price Prediction</h1>
            <p>Weighted Ensemble (Ridge + LightGBM + CatBoost) • IIT Madras MLP Project</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Info
    with st.sidebar:
        st.header("About This App")
        st.write(
            "Predicts residential property prices (in **₹ Lakhs**) using a leak-free "
            "feature engineering pipeline and a weighted ensemble trained on 10,000 listings."
        )
        st.markdown("**Ensemble Weights**")
        st.markdown("- Ridge Regression: `20%`\n- LightGBM: `40%`\n- CatBoost: `40%`")
        st.markdown("**Validation Performance**")
        st.markdown("- Original-Scale $R^2$: `0.6551`\n- Log-RMSE: `0.3162`")
        st.markdown(
            "[Kaggle Competition](https://www.kaggle.com/competitions/mlp-term-3-2025-kaggle-assignment-1)"
        )

    # Check if exported joblib bundle exists
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at `{MODEL_PATH}`.")
        st.info(
            "To run predictions:\n"
            "1. Open `notebooks/house_price_prediction.ipynb` and run **Section 11** to export `house_price_model.joblib`.\n"
            "2. Place `house_price_model.joblib` inside the `models/` folder.\n"
            "3. Refresh this page."
        )
        st.stop()

    bundle = load_model_bundle(MODEL_PATH)
    ui_opts = bundle.get("ui_options", {})

    locations = ui_opts.get("locations", ["Other"])
    area_types = ui_opts.get("area_types", ["type_I", "type_II", "type_III"])
    availabilities = ui_opts.get("availabilities", ["Ready To Move"])
    sizes = ui_opts.get("sizes", ["1 BHK", "2 BHK", "3 BHK", "4 BHK"])

    # Clean, compact 2-column input form
    with st.form("prediction_form"):
        st.subheader("Property Details")
        col1, col2 = st.columns(2)

        with col1:
            location = st.selectbox("Location", options=locations, index=0)
            area_type = st.selectbox("Area Type", options=area_types, index=0)
            default_avail_idx = (
                availabilities.index("Ready To Move") if "Ready To Move" in availabilities else 0
            )
            availability = st.selectbox(
                "Availability", options=availabilities, index=default_avail_idx
            )
            default_size_idx = sizes.index("2 BHK") if "2 BHK" in sizes else 0
            size = st.selectbox("Property Size (BHK / Bedrooms)", options=sizes, index=default_size_idx)

        with col2:
            total_sqft = st.number_input(
                "Total Area (Sq. Ft.)",
                min_value=200.0,
                max_value=25000.0,
                value=1250.0,
                step=50.0,
            )
            bath = st.number_input("Bathrooms", min_value=1, max_value=15, value=2, step=1)
            balcony = st.number_input("Balconies", min_value=0, max_value=5, value=1, step=1)

        submitted = st.form_submit_button(
            "Predict House Price", type="primary", use_container_width=True
        )

    if submitted:
        user_input = {
            "area_type": area_type,
            "availability": availability,
            "location": location,
            "size": size,
            "total_sqft": float(total_sqft),
            "bath": float(bath),
            "balcony": float(balcony),
        }

        preds = predict_price(user_input, bundle)
        est_lakhs = preds["ensemble"]
        price_per_sqft = (est_lakhs * 100_000) / total_sqft
        crore_note = f" (~₹{est_lakhs / 100:.2f} Cr)" if est_lakhs >= 100 else ""

        # Highlighted Result Card
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated Property Price</div>
                <p class="result-value">₹ {est_lakhs:,.2f} Lakhs{crore_note}</p>
                <div class="result-sub">Approx. ₹ {price_per_sqft:,.0f} / sq. ft. • {size} in {location}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Optional compact breakdown of ensemble components
        with st.expander("View Individual Model Breakdown"):
            m1, m2, m3 = st.columns(3)
            m1.metric("Ridge (20%)", f"₹ {preds['ridge']:.2f} L")
            m2.metric("LightGBM (40%)", f"₹ {preds['lightgbm']:.2f} L")
            m3.metric("CatBoost (40%)", f"₹ {preds['catboost']:.2f} L")


if __name__ == "__main__":
    main()
