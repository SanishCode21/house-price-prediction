
import streamlit as st


def render_footer():

    st.divider()

    # Footer layout
    with st.container():

        st.markdown(
            "<div style='text-align: center;'>"
            "<h3>🏡 House Price Prediction</h3>"
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div style='text-align: center;'>"
            "Designed and Developed by <b>Sanish Kumar</b>"
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div style='text-align: center;'>"
            "<a href='https://github.com/SanishCode21' target='_blank'>GitHub</a>"
            " &nbsp; | &nbsp; "
            "<a href='https://www.linkedin.com/in/sanish-k-163679289/' "
            "target='_blank'>LinkedIn</a>"
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown("")

        st.markdown(
            "<div style='text-align: center; color: gray; "
            "font-size: 13px;'>"
            "Built with Python, Streamlit and Machine Learning"
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div style='text-align: center; color: gray; "
            "font-size: 12px;'>"
            "IIT Madras BS Degree Project | Machine Learning Kaggle Task"
            "</div>",
            unsafe_allow_html=True
        )

