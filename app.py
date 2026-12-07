"""Streamlit app: enter customer details, get churn probability."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")
model = joblib.load("models/churn_model.joblib")

st.title("📉 Customer Churn Predictor")
st.write("Enter a telecom customer's details to estimate the chance they will leave.")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 18.0, 120.0, 70.0)
with col2:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    no_net = "No internet service"
    opts = ["No", "Yes"] if internet != "No" else [no_net]
    security = st.selectbox("Online Security", opts)
    backup = st.selectbox("Online Backup", opts)
    protection = st.selectbox("Device Protection", opts)
    support = st.selectbox("Tech Support", opts)
    tv = st.selectbox("Streaming TV", opts)
    movies = st.selectbox("Streaming Movies", opts)

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": monthly * tenure,
    }])
    prob = model.predict_proba(row)[0, 1]
    st.metric("Churn probability", f"{prob:.0%}")
    st.progress(float(prob))
    if prob >= 0.5:
        st.error("⚠️ High risk: this customer is likely to churn.")
    else:
        st.success("✅ Low risk: this customer is likely to stay.")
