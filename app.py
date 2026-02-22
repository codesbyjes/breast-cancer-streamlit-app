import streamlit as st
import numpy as np
import joblib

model = joblib.load("breast_cancer_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Breast Cancer Detection App")

st.write("Enter feature values below:")

features = []

for i in range(30):
    value = st.number_input(f"Feature {i+1}", value=0.0)
    features.append(value)

if st.button("Predict"):
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    if prediction[0] == 1:
        st.error("Malignant (Cancer Detected)")
    else:
        st.success("Benign (No Cancer)")