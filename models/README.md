# Trained Models

This directory stores the serialized model bundle exported from the notebook for inference in the Streamlit web app (`app/streamlit_app.py`).

## How to Generate `house_price_model.joblib`

1. Open `notebooks/house_price_prediction.ipynb` (on Kaggle or locally) and run all cells through **Section 11: Export Best Trained Model & Preprocessing Bundle (`joblib`)**.
2. Download the generated `house_price_model.joblib` file and place it directly inside this `models/` folder:
   ```text
   models/
   ├── README.md
   └── house_price_model.joblib
   ```
3. Launch the app from the repository root:
   ```bash
   streamlit run app/streamlit_app.py
   ```
