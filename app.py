
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Lung Cancer Prediction", layout="centered")

st.title("🫁 Lung Cancer Prediction App")
st.write("Enter patient details to predict lung cancer risk")

model = joblib.load("model.pkl")
data = pd.read_csv("lung_cancer.csv")

input_data = {}

for col in data.drop("LUNG_CANCER", axis=1).columns:
    input_data[col] = st.selectbox(col, sorted(data[col].unique()))

if st.button("Predict"):
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    if prediction == 1:
        st.error("⚠️ High risk of Lung Cancer")
    else:
        st.success("✅ Low risk of Lung Cancer")
