import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and feature columns
model, feature_columns = joblib.load("models/house_price_model.pkl")

st.set_page_config(page_title="🏡 House Price Predictor", layout="wide")
st.title("🏡 House Price Prediction")
st.markdown("### Enter the details below to estimate your house price")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📏 House Specifications")
    area = st.number_input("Total Area (sq ft)", min_value=100.0, max_value=10000.0, step=10.0)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5])
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4])
    stories = st.selectbox("Number of Stories", [1, 2, 3, 4])
    parking = st.selectbox("Parking Spaces", [0, 1, 2, 3])

with col2:
    st.subheader("🏠 Features & Amenities")
    mainroad = st.radio("Main Road Access", ['yes', 'no'])
    guestroom = st.radio("Guest Room", ['yes', 'no'])
    basement = st.radio("Basement", ['yes', 'no'])
    hotwaterheating = st.radio("Hot Water Heating", ['yes', 'no'])
    airconditioning = st.radio("Air Conditioning", ['yes', 'no'])
    prefarea = st.radio("Preferred Area", ['yes', 'no'])
    furnishingstatus = st.radio("Furnishing Status", ['furnished', 'semi-furnished', 'unfurnished'])

# Prepare input
input_data = {
    'area': area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'stories': stories,
    'parking': parking,
    'mainroad': int(mainroad == 'yes'),
    'guestroom': int(guestroom == 'yes'),
    'basement': int(basement == 'yes'),
    'hotwaterheating': int(hotwaterheating == 'yes'),
    'airconditioning': int(airconditioning == 'yes'),
    'prefarea': int(prefarea == 'yes'),
    'furnishingstatus_semi-furnished': int(furnishingstatus == 'semi-furnished'),
    'furnishingstatus_unfurnished': int(furnishingstatus == 'unfurnished')
}

input_df = pd.DataFrame([input_data], columns=feature_columns)

st.markdown("---")
if st.button("🔮 Predict House Price"):
    try:
        prediction = model.predict(input_df)[0]
        st.success(f"🏠 Estimated Price: ₹ {round(prediction):,}")
    except Exception as e:
        st.error(f"Error: {str(e)}")

st.markdown("---")
st.caption("Made with ❤️ using Streamlit | House Price Prediction Project")
