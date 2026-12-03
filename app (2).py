import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Cached Model Loading ---
# Using @st.cache_resource ensures the model is loaded once and kept in memory across user interactions.
@st.cache_resource
def load_diabetes_model():
    try:
        loaded_model = joblib.load('diabetes_prediction_model.joblib')
        return loaded_model
    except Exception as e:
        return None

model = load_diabetes_model()
if model is None:
    st.warning("Model file 'diabetes_prediction_model.joblib' not found. Using the active runtime variable.")

# Hospital list for high-risk patients (15 hospitals in 10 countries)
hospitals_db = [
    {"Country": "United States", "Hospital": "Mayo Clinic", "City": "Rochester, MN"},
    {"Country": "United States", "Hospital": "Cleveland Clinic", "City": "Cleveland, OH"},
    {"Country": "United Kingdom", "Hospital": "Guy's and St Thomas' NHS Foundation Trust", "City": "London"},
    {"Country": "Canada", "Hospital": "Toronto General Hospital", "City": "Toronto"},
    {"Country": "Germany", "Hospital": "Charité - Universitätsmedizin Berlin", "City": "Berlin"},
    {"Country": "Singapore", "Hospital": "Singapore General Hospital", "City": "Singapore"},
    {"Country": "Japan", "Hospital": "The University of Tokyo Hospital", "City": "Tokyo"},
    {"Country": "Australia", "Hospital": "Royal Melbourne Hospital", "City": "Melbourne"},
    {"Country": "India", "Hospital": "Apollo Hospitals", "City": "Chennai"},
    {"Country": "India", "Hospital": "All India Institute of Medical Sciences (AIIMS)", "City": "New Delhi"},
    {"Country": "South Africa", "Hospital": "Groote Schuur Hospital", "City": "Cape Town"},
    {"Country": "South Africa", "Hospital": "Chris Hani Baragwanath Hospital", "City": "Johannesburg"},
    {"Country": "Japan", "Hospital": "Juntendo University Hospital", "City": "Tokyo"},
    {"Country": "Australia", "Hospital": "Royal Prince Alfred Hospital", "City": "Sydney"},
    {"Country": "Germany", "Hospital": "Ludwig Maximilian University Hospital", "City": "Munich"}
]

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

# CSS Styles
st.markdown("""
    <style>
    .main-title {
        text-align: center;
        color: #FF4B4B;
    }
    .disclaimer {
        font-size: 11px;
        color: #888888;
        margin-top: 15px;
        font-style: italic;
        line-height: 1.4;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>⚕️ Diabetes Risk & Prediction App</h1>", unsafe_allow_html=True)
st.write("This interactive tool helps calculate your BMI and assesses your statistical risk of diabetes using advanced machine learning algorithms.")

# BMI Calculator Section
st.subheader("⚖️ Step 1: Calculate Your Body Mass Index (BMI)")
col_bmi1, col_bmi2 = st.columns(2)
with col_bmi1:
    weight = st.number_input("Weight (kg)", min_value=10.0, max_value=250.0, value=70.0, step=0.1)
with col_bmi2:
    height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=175.0, step=1.0)

calculated_bmi = 25.0
if height > 0:
    calculated_bmi = weight / ((height / 100.0) ** 2)
    if calculated_bmi < 18.5:
        status = "Underweight"
    elif 18.5 <= calculated_bmi < 24.9:
        status = "Normal weight"
    elif 25.0 <= calculated_bmi < 29.9:
        status = "Overweight"
    else:
        status = "Obese"
    st.info(f"Calculated BMI: {calculated_bmi:.2f} ({status})")

# Health Information Form
st.subheader("📋 Step 2: Input Patient Health Metrics")
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    age = st.slider("Age", min_value=1, max_value=100, value=30)
    hypertension = st.selectbox("History of Hypertension?", ["No", "Yes"])
    heart_disease = st.selectbox("History of Heart Disease?", ["No", "Yes"])

with col2:
    smoking_history = st.selectbox("Smoking History", ["never", "No Info", "current", "former", "ever", "not current"])
    # Pre-fill BMI with calculated result from above
    bmi = st.number_input("Body Mass Index (BMI)", min_value=5.0, max_value=90.0, value=float(round(calculated_bmi, 2)))
    hb_level = st.number_input("HbA1c Level (average blood sugar)", min_value=3.5, max_value=9.0, value=5.5, step=0.1)
    glucose_level = st.slider("Blood Glucose Level (mg/dL)", min_value=50, max_value=300, value=120)

hypertension_val = 1 if hypertension == "Yes" else 0
heart_disease_val = 1 if heart_disease == "Yes" else 0

input_df = pd.DataFrame({
    'gender': [str(gender)],
    'age': [float(age)],
    'hypertension': [int(hypertension_val)],
    'heart_disease': [int(heart_disease_val)],
    'smoking_history': [str(smoking_history)],
    'bmi': [float(bmi)],
    'HbA1c_level': [float(hb_level)],
    'blood_glucose_level': [int(glucose_level)]
}).astype({
    'gender': 'object', 'age': 'float64', 'hypertension': 'int64',
    'heart_disease': 'int64', 'smoking_history': 'object', 'bmi': 'float64',
    'HbA1c_level': 'float64', 'blood_glucose_level': 'int64'
})

# Predict
if st.button("🔮 Run Diabetes Prediction Assessment", type="primary"):
    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        risk_percentage = probabilities[1] * 100
        
        st.markdown("--- ")
        if prediction == 1:
            st.error(f"🚨 **High Risk of Diabetes Detected! (Risk Probability: {risk_percentage:.2f}%)**")
            st.warning("⚠️ **We strongly recommend that you contact a healthcare professional or hospital immediately for physical screenings.**")
            
            # List Recommended Hospitals
            st.subheader("🏥 Recommended Hospitals Globally")
            for idx, h in enumerate(hospitals_db):
                st.markdown(f"{idx+1}. **{h['Hospital']}** - {h['City']}, {h['Country']}")
        else:
            st.success(f"✅ **Low Risk of Diabetes (Risk Probability: {risk_percentage:.2f}%)**")
            st.write("Your health metrics align with a lower statistical threshold of diabetes risk.")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# Disclaimer
st.markdown("<p class='disclaimer'>* Disclaimer: This application is a predictive machine learning tool and is NOT a diagnostic tool. Please consult with a medical professional for actual clinical evaluations.</p>", unsafe_allow_html=True)

# Feature Explanations
st.markdown("--- ")
st.subheader("📚 Feature Explanations to Help You Understand Your Risk:")
st.markdown("""
* **Age:** Older age naturally increases metabolic disease risks as biological mechanisms slow down.
* **Hypertension & Heart Disease:** High blood pressure or cardiovascular damage indicates heightened stress on vascular systems associated with insulin resistance.
* **Smoking History:** Tobacco toxins cause cell oxidation and degrade how cleanly your liver and muscles utilize insulin.
* **BMI (Body Mass Index):** Elevated scores reflect additional adipose fat which releases free fatty acids, directly interfering with glucose metabolism.
* **HbA1c Level:** A crucial indicator measuring your average blood sugar over the last 90 days. High readings mean systemically high sugar levels.
""")
