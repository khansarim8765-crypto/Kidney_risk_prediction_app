
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Reuse your defined feature columns
FEATURE_COLS = [
    "age",
    "blood_pressure",
    "specific_gravity",
    "albumin",
    "sugar",
    "blood_urea",
    "serum_creatinine",
    "sodium",
    "potassium",
    "hemoglobin",
    "hypertension",
    "diabetes_mellitus",
]

@st.cache_resource
def load_model():
    # Change this path to match your actual model path
    model_path = Path("model.joblib")
    if not model_path.exists():
        return None
    return joblib.load(model_path)

# Set page title and layout
st.set_page_config(page_title="Chronic Kidney Disease Risk Predictor", layout="wide")

st.title("🏥 Chronic Kidney Disease Risk Prediction App")
st.write("""
This interactive application predicts the likelihood of chronic kidney disease using clinical biomarkers.
*Disclaimer: For research and educational purposes only. Not to be used as professional medical advice.*
""")

model = load_model()

if model is None:
    st.warning("⚠️ `model.joblib` was not found. Please train your model and place it in the application directory.")
else:
    # Setup tabs for Single and Batch prediction
    tab1, tab2 = st.tabs(["Single Patient Assessment", "Batch CSV Predictions"])
    
    with tab1:
        st.header("Patient Clinical Indicators")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.slider("Age", 1, 100, 45)
            blood_pressure = st.slider("Blood Pressure (mm/Hg)", 50, 180, 80)
            specific_gravity = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025], index=3)
            albumin = st.selectbox("Albumin Level (0-5)", [0, 1, 2, 3, 4, 5], index=0)
            
        with col2:
            sugar = st.selectbox("Sugar Level (0-5)", [0, 1, 2, 3, 4, 5], index=0)
            blood_urea = st.number_input("Blood Urea (mg/dL)", value=40.0)
            serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", value=1.2)
            sodium = st.number_input("Sodium (mEq/L)", value=138.0)
            
        with col3:
            potassium = st.number_input("Potassium (mEq/L)", value=4.1)
            hemoglobin = st.number_input("Hemoglobin (g/dL)", value=13.5)
            hypertension = st.selectbox("Hypertension", ["No", "Yes"]) == "Yes"
            diabetes_mellitus = st.selectbox("Diabetes Mellitus", ["No", "Yes"]) == "Yes"
            
        threshold = st.slider("Decision Threshold (Probability)", 0.0, 1.0, 0.50, step=0.05)
        
        # Prepare the single sample dataframe
        input_data = pd.DataFrame([[
            age, blood_pressure, specific_gravity, albumin, sugar, blood_urea, 
            serum_creatinine, sodium, potassium, hemoglobin, 
            1 if hypertension else 0, 1 if diabetes_mellitus else 0
        ]], columns=FEATURE_COLS)
        
        if st.button("Predict Risk", type="primary"):
            risk_prob = model.predict_proba(input_data)[0, 1]
            is_flagged = risk_prob >= threshold
            
            st.write("--- ")
            if is_flagged:
                st.error(f"🚨 **High Risk Flagged!** Risk Probability: **{risk_prob:.1%}** (Threshold: {threshold:.0%})")
            else:
                st.success(f"✅ **Low Risk.** Risk Probability: **{risk_prob:.1%}** (Threshold: {threshold:.0%})")
                
    with tab2:
        st.header("Upload Batch CSV Data")
        uploaded_file = st.file_uploader("Choose a CSV file containing clinical features", type="csv")
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write("### Uploaded Data Preview", df.head())
            
            missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
            if missing_cols:
                st.error(f"The uploaded CSV is missing the following required features: {missing_cols}")
            else:
                if st.button("Run Batch Assessment"):
                    probs = model.predict_proba(df[FEATURE_COLS])[:, 1]
                    df["risk_probability"] = probs
                    df["flagged"] = df["risk_probability"] >= threshold
                    
                    st.write("### Predictions Results", df)
                    
                    # Allow downloading of prediction results
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Predictions CSV", data=csv, file_name="batch_predictions.csv", mime="text/csv")
