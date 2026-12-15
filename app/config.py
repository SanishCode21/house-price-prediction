from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"

# Application configuration
APP_TITLE = "House Price Predictor | IITM MLP"
PAGE_ICON = "🏠"

# Ensemble weights
ENSEMBLE_WEIGHTS = {
    "ridge": 0.20,
    "lightgbm": 0.40,
    "catboost": 0.40,
}
