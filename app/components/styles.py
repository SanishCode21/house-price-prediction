import streamlit as st


def configure_page():
    """Configure Streamlit page settings."""

    st.set_page_config(
        page_title="House Price Predictor | IITM MLP",
        page_icon="🏠",
        layout="centered",
        initial_sidebar_state="expanded",
    )


def apply_custom_styles():
    """Apply custom CSS styling."""

    st.markdown(
        """
        <style>
            .main-header {
                padding: 1.25rem 1.5rem;
                border-radius: 12px;
                background: linear-gradient(
                    135deg, #0f172a 0%, #1e3a5f 100%
                );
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
                background: linear-gradient(
                    135deg, #ecfdf5 0%, #d1fae5 100%
                );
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

            .app-footer {
                text-align: center;
                padding: 1.5rem 0;
                margin-top: 2rem;
                border-top: 1px solid #d1d5db;
                color: #64748b;
                font-size: 0.9rem;
            }

            .app-footer a {
                color: #2563eb;
                text-decoration: none;
                font-weight: 600;
                margin: 0 8px;
            }

            .app-footer a:hover {
                text-decoration: underline;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    