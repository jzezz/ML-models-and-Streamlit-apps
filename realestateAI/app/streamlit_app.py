import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ------------------------------
# Load Models & Pipeline
# ------------------------------
@st.cache_resource
def load_models():
    clf = joblib.load("models/best_classification_model.pkl")
    reg = joblib.load("models/best_regression_model.pkl")
    pipeline = joblib.load("models/preprocessing_pipeline.pkl")
    return clf, reg, pipeline

clf_model, reg_model, preprocess = load_models()

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="🏠 Real Estate Price & Investment Predictor", layout="wide")

st.title("🏠 Real Estate Investment & Price Prediction App")
st.write("Fill in property details below to check if it's a good investment and get a future price estimation.")

# ------------------------------
# User Input Form
# ------------------------------
with st.form("user_input"):

    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox("City", ["Mumbai", "Bangalore", "Pune", "Hyderabad", "Delhi", "Other"])
        size = st.number_input("Size (sqft)", min_value=200, max_value=10000, value=1200)
        bhk = st.slider("BHK", 1, 6, 2)

    with col2:
        price = st.number_input("Current Price (in Lakhs)", min_value=5.0, max_value=5000.0, value=75.0)
        age = st.number_input("Property Age (Years)", min_value=0, max_value=100, value=5)
        furnishing = st.selectbox("Furnishing Type", ["Unfurnished", "Semi-Furnished", "Fully Furnished"])

    submitted = st.form_submit_button("Predict 🔍")

# ------------------------------
# Prediction Logic
# ------------------------------
if submitted:
    # Create input for prediction
    input_data = pd.DataFrame([{
        "City": city,
        "Size": size,
        "BHK": bhk,
        "Price": price,
        "Age_of_Property": age,
        "Furnishing": furnishing
    }])

    # Apply preprocessing
    processed = preprocess.transform(input_data)

    # Predictions
    investment_result = clf_model.predict(processed)[0]
    future_price = reg_model.predict(processed)[0]

    # Convert Lakhs to INR format if needed
    future_price_in_lakhs = round(future_price, 2)

    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        if investment_result == 1:
            st.success("✔ This property is considered a **GOOD investment** based on current trends.")
        else:
            st.error("⚠ This property may **not be a good investment** right now.")

    with col2:
        st.info(f"💰 **Estimated Future Price (5 Years):** ₹ {future_price_in_lakhs} Lakhs")

    # ------------------------------
    # Extra Analytics
    # ------------------------------
    st.write("---")
    st.subheader("📈 Additional Insights")

    appreciation = future_price_in_lakhs - price
    roi = (appreciation / price) * 100

    st.write(f"Expected Appreciation: **₹ {round(appreciation,2)} Lakhs**")
    st.write(f"Return on Investment (ROI): **{round(roi,2)} %**")
