import numpy as np

from utils.preprocessing import preprocess_input


def predict_price(user_input: dict, bundle: dict) -> dict:
    """
    Generate predictions from individual models
    and the weighted ensemble.

    Returns prices in ₹ Lakhs.
    """

    x_scaled = preprocess_input(user_input, bundle)

    models = bundle["models"]
    weights = bundle["weights"]

    # Individual model predictions (log scale)
    ridge_log = float(
        models["ridge"].predict(x_scaled)[0]
    )

    lgb_log = float(
        models["lightgbm"].predict(x_scaled)[0]
    )

    cat_log = float(
        models["catboost"].predict(x_scaled)[0]
    )

    # Weighted ensemble prediction
    ensemble_log = (
        weights["ridge"] * ridge_log
        + weights["lightgbm"] * lgb_log
        + weights["catboost"] * cat_log
    )

    # Convert predictions back to original scale
    return {
        "ensemble": float(np.expm1(ensemble_log)),
        "ridge": float(np.expm1(ridge_log)),
        "lightgbm": float(np.expm1(lgb_log)),
        "catboost": float(np.expm1(cat_log)),
    }
