import streamlit as st
import pandas as pd
import joblib

# Saved preprocessing + model pipeline (scaler and model together),
# plus the decision threshold chosen on validation data.
bundle = joblib.load("model_pipeline.pkl")
pipeline = bundle["pipeline"]
threshold = bundle["threshold"]
model_name = bundle["model_name"]
expected_columns = bundle["feature_columns"]

st.title("Heart Disease Risk Checker")
st.warning(
    "⚠️ **Educational demo only — this is not a medical diagnosis.** "
    "The model was trained on public examination data for a college "
    "project. It cannot confirm or rule out heart disease. "
    "For any health concern, please consult a qualified doctor."
)
st.markdown("Provide the following details to see the model's estimated risk:")
st.caption(f"Deployed model: {model_name} "
           "(selected by recall, F1, ROC-AUC and false-negative cost, "
           "not accuracy alone)")

# Collect user input
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
height = st.number_input("Height (cm)", 120, 210, 165)
weight = st.number_input("Weight (kg)", 35.0, 200.0, 70.0)
systolic_bp = st.number_input("Systolic Blood Pressure (mm Hg)", 80, 220, 120)
diastolic_bp = st.number_input("Diastolic Blood Pressure (mm Hg)", 40, 140, 80)
cholesterol = st.selectbox(
    "Cholesterol Level", ["Normal", "Above Normal", "Well Above Normal"])
glucose = st.selectbox(
    "Glucose Level", ["Normal", "Above Normal", "Well Above Normal"])
smoking = st.selectbox("Smoking", ["Y", "N"])
alcohol = st.selectbox("Alcohol Intake", ["Y", "N"])
physical_activity = st.selectbox("Physical Activity", ["Y", "N"])

# When Predict is clicked
if st.button("Predict"):

    # Features calculated from the inputs (same as in the notebook)
    bmi = weight / ((height / 100) ** 2)
    pulse_pressure = systolic_bp - diastolic_bp
    mean_bp = (systolic_bp + 2 * diastolic_bp) / 3

    # Create a raw input dictionary
    raw_input = {
        'Age': age,
        'Height': height,
        'Weight': weight,
        'SystolicBP': systolic_bp,
        'DiastolicBP': diastolic_bp,
        'BMI': bmi,
        'PulsePressure': pulse_pressure,
        'MeanBP': mean_bp,
        'Sex_' + sex: 1,
        'Cholesterol_' + cholesterol: 1,
        'Glucose_' + glucose: 1,
        'Smoking_' + smoking: 1,
        'Alcohol_' + alcohol: 1,
        'PhysicalActivity_' + physical_activity: 1
    }

    # Create input dataframe
    input_df = pd.DataFrame([raw_input])

    # Fill in missing columns with 0s
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[expected_columns]

    # Model score: probability for Logistic Regression,
    # decision score for SVM. Compare with the validation threshold,
    # which was lowered to catch more true cases (higher recall),
    # because missing a real case costs more than a false alarm.
    if hasattr(pipeline, "predict_proba"):
        score = pipeline.predict_proba(input_df)[0][1]
        st.write(f"Estimated risk score: **{score * 100:.1f}%**")
    else:
        score = pipeline.decision_function(input_df)[0]

    # Show result (educational wording, not a diagnosis)
    if score >= threshold:
        st.error("⚠️ Higher estimated risk — please get checked by a doctor. "
                 "This demo cannot diagnose heart disease.")
    else:
        st.success("✅ Lower estimated risk — this does not rule out "
                   "heart disease. Regular health check-ups are still important.")
