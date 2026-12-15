import numpy as np
import pandas as pd


def preprocess_input(user_input: dict, bundle: dict) -> np.ndarray:
    """
    Apply feature engineering and fitted preprocessing
    transformations to user-provided property details.
    """

    df = pd.DataFrame([user_input])

    # 1. Feature engineering
    df["bhk"] = (
        df["size"]
        .astype(str)
        .str.extract(r"(\d+)")
        .astype(float)
    )

    df["bath_per_bhk"] = df["bath"] / (df["bhk"] + 1.0)

    df["sqft_per_bhk"] = (
        df["total_sqft"] /
        df["bhk"].replace(0, np.nan)
    )

    df["is_ready_to_move"] = (
        df["availability"] == "Ready To Move"
    ).astype(int)

    # 2. Rare location grouping
    frequent_locs = set(bundle["frequent_locs"])

    df["location"] = (
        df["location"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .apply(
            lambda loc: loc if loc in frequent_locs else "Other"
        )
    )

    # 3. Fill missing categorical values
    cat_cols = bundle["cat_cols"]

    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

    # 4. One-hot encoding
    df_encoded = pd.get_dummies(
        df,
        columns=cat_cols,
        drop_first=False,
    )

    # 5. Align with training feature columns
    df_aligned = df_encoded.reindex(
        columns=bundle["feature_columns"],
        fill_value=0,
    )

    # 6. Log transformation
    for col in bundle["skewed_cols"]:
        if col in df_aligned.columns:
            df_aligned[col] = np.log1p(
                np.maximum(
                    df_aligned[col].astype(float),
                    0.0,
                )
            )

    # 7. Imputation
    x_imputed = bundle["imputer"].transform(df_aligned)

    # 8. Scaling
    x_scaled = bundle["scaler"].transform(x_imputed)

    return x_scaled
