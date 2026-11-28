"""Streamlit frontend that sends flower measurements to the FastAPI /predict endpoint."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Iris Classifier", page_icon="🌸")
st.title("🌸 Iris Flower Classifier")
st.write("Enter the flower measurements and the ML model (served by FastAPI) will predict the species.")

# API status
try:
    status = requests.get(f"{API_URL}/", timeout=3).json()["message"]
    st.success(f"API status: {status}")
except Exception:
    st.error(f"API is not reachable at {API_URL}. Start the FastAPI service first.")

with st.form("features"):
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.1, 0.1)
        sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.5, 0.1)
    with col2:
        petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 1.4, 0.1)
        petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 0.2, 0.1)
    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()
        st.subheader(f"Prediction: **{result['class_name']}**")
        st.metric("Confidence", f"{result['probability'] * 100:.1f}%")
        with st.expander("Request and response"):
            st.json({"request": payload, "response": result})
    except Exception as e:
        st.error(f"Prediction failed: {e}")
