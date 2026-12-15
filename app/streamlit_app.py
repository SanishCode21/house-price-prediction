import streamlit as st

from config import APP_TITLE, PAGE_ICON
from components.styles import configure_page, apply_custom_styles
from components.footer import render_footer
from utils.model_loader import load_model_bundle
from utils.predictor import predict_price


def render_header():
    """Display application heading."""

    st.markdown(
        """
        <div class="main-header">
            <h1>🏠 House Price Prediction</h1>
            <p>
                Weighted Ensemble (Ridge + LightGBM + CatBoost)
                • IIT Madras MLP Project
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Display project information and model performance."""

    with st.sidebar:
        st.header("About This App")

        st.write(
            "Predicts residential property prices in ₹ Lakhs "
            "using a feature engineering pipeline and "
            "weighted ensemble trained on 10,000 listings."
        )

        st.markdown("### Ensemble Weights")
        st.markdown(
            "- Ridge Regression: `20%`\n"
            "- LightGBM: `40%`\n"
            "- CatBoost: `40%`"
        )

        st.markdown("### Validation Performance")
        st.markdown(
            "- Original-Scale R²: `0.6551`\n"
            "- Log-RMSE: `0.3162`"
        )

        st.markdown(
            "[Kaggle Competition]"
            "(https://www.kaggle.com/competitions/"
            "mlp-term-3-2025-kaggle-assignment-1)"
        )


def render_prediction_form(bundle):
    """Collect property details from the user."""

    ui_opts = bundle.get("ui_options", {})

    locations = ui_opts.get("locations", ["Other"])
    area_types = ui_opts.get(
        "area_types",
        ["type_I", "type_II", "type_III"],
    )
    availabilities = ui_opts.get(
        "availabilities",
        ["Ready To Move"],
    )
    sizes = ui_opts.get(
        "sizes",
        ["1 BHK", "2 BHK", "3 BHK", "4 BHK"],
    )

    with st.form("prediction_form"):

        st.subheader("Property Details")

        col1, col2 = st.columns(2)

        with col1:
            location = st.selectbox(
                "Location",
                options=locations,
                index=0,
            )

            area_type = st.selectbox(
                "Area Type",
                options=area_types,
                index=0,
            )

            default_avail_idx = (
                availabilities.index("Ready To Move")
                if "Ready To Move" in availabilities
                else 0
            )

            availability = st.selectbox(
                "Availability",
                options=availabilities,
                index=default_avail_idx,
            )

            default_size_idx = (
                sizes.index("2 BHK")
                if "2 BHK" in sizes
                else 0
            )

            size = st.selectbox(
                "Property Size (BHK / Bedrooms)",
                options=sizes,
                index=default_size_idx,
            )

        with col2:
            total_sqft = st.number_input(
                "Total Area (Sq. Ft.)",
                min_value=200.0,
                max_value=25000.0,
                value=1250.0,
                step=50.0,
            )

            bath = st.number_input(
                "Bathrooms",
                min_value=1,
                max_value=15,
                value=2,
                step=1,
            )

            balcony = st.number_input(
                "Balconies",
                min_value=0,
                max_value=5,
                value=1,
                step=1,
            )

        submitted = st.form_submit_button(
            "Predict House Price",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        return {
            "area_type": area_type,
            "availability": availability,
            "location": location,
            "size": size,
            "total_sqft": float(total_sqft),
            "bath": float(bath),
            "balcony": float(balcony),
        }

    return None



import re
import streamlit as st


def render_prediction_results(user_input, bundle):

    # Generate predictions
    predictions = predict_price(user_input, bundle)

    estimated_price = predictions["ensemble"]

    # Extract property information
    total_sqft = float(user_input["total_sqft"])

    size_value = str(user_input["size"])
    match = re.search(r"\d+", size_value)
    bhk = int(match.group()) if match else 0

    location = user_input["location"]

    price_per_sqft = (
        estimated_price * 100000 / total_sqft
        if total_sqft > 0 else 0
    )

    # Prediction results section
    st.divider()

    st.subheader("🏡 Property Valuation")
    st.caption("Your property's estimated market value based on our ensemble ML model.")

    # Main prediction card
    with st.container(border=True):

        st.markdown("#### Estimated Property Price")

        st.metric(
            label="Ensemble Prediction",
            value=f"₹ {estimated_price:,.2f} Lakhs"
        )

        st.divider()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Price per Sq. Ft.",
                value=f"₹ {price_per_sqft:,.0f}"
            )

        with col2:
            st.metric(
                label="Configuration",
                value=f"{bhk} BHK"
            )

        with col3:
            st.metric(
                label="Area",
                value=f"{total_sqft:,.0f} Sq. Ft."
            )

        st.caption(f"📍 Property Location: {location}")

    # Individual model breakdown
    st.subheader("Model Prediction Breakdown")

    st.caption(
        "Compare predictions from the three models "
        "that contribute to the final ensemble estimate."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("**Ridge Regression**")
            st.metric(
                label="Predicted Price",
                value=f"₹ {predictions['ridge']:,.2f} L"
            )
            st.caption("Ensemble weight: 20%")

    with col2:
        with st.container(border=True):
            st.markdown("**LightGBM**")
            st.metric(
                label="Predicted Price",
                value=f"₹ {predictions['lightgbm']:,.2f} L"
            )
            st.caption("Ensemble weight: 40%")

    with col3:
        with st.container(border=True):
            st.markdown("**CatBoost**")
            st.metric(
                label="Predicted Price",
                value=f"₹ {predictions['catboost']:,.2f} L"
            )
            st.caption("Ensemble weight: 40%")

    st.caption(
        "Note: These values are machine-learning estimates, "
        "not guaranteed property transaction prices."
    )

def main():

    configure_page()
    apply_custom_styles()

    render_header()
    render_sidebar()

    try:
        bundle = load_model_bundle()

    except FileNotFoundError as error:
        st.error(str(error))
        st.info(
            "Export the trained model bundle from Section 11 "
            "of the notebook and place it inside the models folder."
        )
        render_footer()
        st.stop()

    user_input = render_prediction_form(bundle)

    if user_input is not None:
        try:
            render_prediction_results(user_input, bundle)
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            st.exception(error)

    render_footer()


if __name__ == "__main__":
    main()
