import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib
import os

st.set_page_config(page_title="Uber Trips Predictor", layout="centered")

st.title("🚕 Uber Trips Prediction App")
st.markdown("Predict expected number of trips based on active vehicles using real Uber data.")

# Load CSV file
file_path = r"C:\Users\keshav yadav\OneDrive\Desktop\Uber-Jan-Feb-FOIL.csv"

if os.path.exists(file_path):
    df = pd.read_csv(file_path)

    # Show raw data
    with st.expander("📂 Show Raw Data"):
        st.dataframe(df.head())

    # Check required columns
    if 'active_vehicles' in df.columns and 'trips' in df.columns:
        # Drop missing values
        df = df.dropna(subset=['active_vehicles', 'trips'])

        # Train model
        X = df[['active_vehicles']]
        y = df['trips']
        model = LinearRegression()
        model.fit(X, y)

        # User input
        st.subheader("🔧 Input Active Vehicles")
        vehicles = st.slider("Number of Active Vehicles", min_value=int(X.min()), max_value=int(X.max()), value=1000)

        # Predict
        X_input = np.array([[vehicles]])
        predicted_trips = model.predict(X_input)[0]

        # Show result
        st.subheader("🔮 Predicted Trips")
        st.success(f"Estimated Trips: {int(predicted_trips):,}")

        # Optional chart
        st.subheader("📈 Trips vs Active Vehicles")
        st.line_chart(df[['active_vehicles', 'trips']].sort_values('active_vehicles'))

    else:
        st.error("❌ CSV file does not contain required columns: 'active_vehicles' and 'trips'.")

else:
    st.error("❌ File not found. Please check the path again.")