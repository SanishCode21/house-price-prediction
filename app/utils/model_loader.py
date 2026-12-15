import joblib
import streamlit as st

from config import MODEL_PATH


@st.cache_resource(show_spinner="Loading trained ensemble model...")
def load_model_bundle():
    """
    Load the exported weighted ensemble model bundle.

    The bundle contains:
    - Trained ML models
    - Imputer and scaler
    - Feature column information
    - Categorical feature information
    - Ensemble weights
    - UI options
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)
