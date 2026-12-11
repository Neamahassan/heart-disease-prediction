import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "heart_model.joblib"

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")
st.title("❤️ Heart Disease Risk Predictor")
st.caption("Educational ML project - NOT a medical diagnosis tool.")

if not MODEL_PATH.exists():
    st.error("الموديل مش موجود. شغّلي الأول:  python src/train.py")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


bundle = load_model()
model = bundle["model"]
st.sidebar.write(f"**Model:** {bundle['model_name']}")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 20, 90, 54)
    sex = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest pain type", [1, 2, 3, 4], format_func=lambda x: {
        1: "1 - Typical angina", 2: "2 - Atypical angina",
        3: "3 - Non-anginal pain", 4: "4 - Asymptomatic"}[x])
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1],
                       format_func=lambda x: "Yes" if x else "No")
    restecg = st.selectbox("Resting ECG", [0, 1, 2], format_func=lambda x: {
        0: "0 - Normal", 1: "1 - ST-T abnormality", 2: "2 - LV hypertrophy"}[x])
with col2:
    thalach = st.number_input("Max heart rate achieved", 60, 220, 150)
    exang = st.selectbox("Exercise-induced angina", [0, 1],
                         format_func=lambda x: "Yes" if x else "No")
    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    slope = st.selectbox("Slope of peak exercise ST", [1, 2, 3], format_func=lambda x: {
        1: "1 - Upsloping", 2: "2 - Flat", 3: "3 - Downsloping"}[x])
    ca = st.selectbox("Major vessels colored by fluoroscopy", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia", [3, 6, 7], format_func=lambda x: {
        3: "3 - Normal", 6: "6 - Fixed defect", 7: "7 - Reversible defect"}[x])

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{"age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
                         "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
                         "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal}])[bundle["features"]]
    p = float(model.predict_proba(row)[0, 1])
    st.metric("Estimated probability of heart disease", f"{p:.1%}")
    st.progress(min(max(p, 0.0), 1.0))
    if p >= 0.5:
        st.error("High risk according to the model. Please consult a doctor.")
    else:
        st.success("Low risk according to the model. This does not replace medical advice.")
